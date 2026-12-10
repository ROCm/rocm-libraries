# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``use_compiler`` routes ``compile_kernel`` to another compiler in a scope.

A run that records launches without a GPU compiles through a stand-in that
returns an artifact holding a placeholder code object. These tests need no GPU
and no COMGR: inside the scope nothing is lowered or compiled.
"""

from __future__ import annotations

import inspect
import threading

import pytest
import rocke.helpers.compile as rcompile
from rocke.core.ir import KernelDef, Region


def _kernel() -> KernelDef:
    return KernelDef(name="placeholder", params=[], body=Region("entry"))


def _artifact(kernel: KernelDef, code: bytes) -> rcompile.KernelArtifact:
    return rcompile.KernelArtifact(kernel=kernel, ir_text="", llvm_text="", hsaco=code)


def test_the_scopes_compiler_gets_the_kernel_and_exactly_the_callers_keywords():
    calls = []

    def stand_in(kernel, **options):
        calls.append((kernel, options))
        return _artifact(kernel, b"placeholder")

    kernel = _kernel()
    with rcompile.use_compiler(stand_in):
        artifact = rcompile.compile_kernel(
            kernel, arch="gfx942", capture_ir_text=False, spec="the caller's spec"
        )
    assert (artifact.kernel_name, artifact.hsaco) == ("placeholder", b"placeholder")
    assert calls == [
        (
            kernel,
            {"arch": "gfx942", "capture_ir_text": False, "spec": "the caller's spec"},
        )
    ]


def test_compile_kernel_keeps_its_own_signature():
    parameters = inspect.signature(rcompile.compile_kernel).parameters
    assert list(parameters)[:3] == ["kernel", "arch", "isa"]
    assert (
        inspect.signature(rcompile.compile_kernel).return_annotation == "KernelArtifact"
    )


def test_compile_kernel_called_from_the_compiler_compiles_for_real():
    """While the scope's compiler runs, no compiler is substituted, so a compiler
    that only watches can call ``compile_kernel`` to compile for real instead of
    coming back to itself."""
    substituted_inside = []

    def watching(kernel, **options):
        substituted_inside.append(rcompile._compiler_override.get())
        return _artifact(kernel, b"watched")

    with rcompile.use_compiler(watching):
        assert rcompile.compile_kernel(_kernel()).hsaco == b"watched"
        assert rcompile._compiler_override.get() is watching
    assert substituted_inside == [None]


def test_the_previous_compiler_is_back_after_the_scope_and_after_a_raise():
    with rcompile.use_compiler(lambda kernel, **_: _artifact(kernel, b"outer")):
        with (
            pytest.raises(RuntimeError, match="body failed"),
            rcompile.use_compiler(lambda kernel, **_: _artifact(kernel, b"inner")),
        ):
            assert rcompile.compile_kernel(_kernel()).hsaco == b"inner"
            raise RuntimeError("body failed")
        assert rcompile.compile_kernel(_kernel()).hsaco == b"outer"
    assert rcompile._compiler_override.get() is None


def test_another_thread_does_not_see_the_scope():
    seen = []
    with rcompile.use_compiler(lambda kernel, **_: _artifact(kernel, b"stand-in")):
        worker = threading.Thread(
            target=lambda: seen.append(rcompile._compiler_override.get())
        )
        worker.start()
        worker.join()
    assert seen == [None]
