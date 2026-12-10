# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``use_compiler`` routes ``compile_kernel`` to another compiler in a scope.

A harness that records launches without a GPU (the dense attention A/B driver's
dry run) compiles through a stand-in that returns a placeholder code object.
These tests need no GPU and no COMGR: inside the scope nothing is lowered or
compiled.
"""

from __future__ import annotations

import threading

import pytest
import rocke.helpers.compile as rcompile
from rocke.core.ir import KernelDef, Region


def _kernel() -> KernelDef:
    return KernelDef(name="placeholder", params=[], body=Region("entry"))


def test_compile_kernel_inside_the_scope_returns_the_given_compilers_result():
    calls = []

    def stand_in(kernel, **options):
        calls.append((kernel.name, options))
        return "placeholder code object"

    kernel = _kernel()
    with rcompile.use_compiler(stand_in):
        artifact = rcompile.compile_kernel(kernel, arch="gfx942", capture_ir_text=False)
    assert artifact == "placeholder code object"
    [(name, options)] = calls
    assert name == "placeholder"
    assert (options["arch"], options["capture_ir_text"]) == ("gfx942", False)


def test_compile_kernel_called_from_the_compiler_compiles_for_real():
    """While the scope's compiler runs, no compiler is substituted, so a compiler
    that only watches can call ``compile_kernel`` to compile for real instead of
    coming back to itself."""
    substituted_inside = []

    def watching(kernel, **options):
        substituted_inside.append(rcompile._compiler_override.get())
        return "watched"

    with rcompile.use_compiler(watching):
        assert rcompile.compile_kernel(_kernel()) == "watched"
        assert rcompile._compiler_override.get() is watching
    assert substituted_inside == [None]


def test_the_previous_compiler_is_back_after_the_scope_and_after_a_raise():
    with rcompile.use_compiler(lambda kernel, **_: "outer"):
        with (
            pytest.raises(RuntimeError, match="body failed"),
            rcompile.use_compiler(lambda kernel, **_: "inner"),
        ):
            assert rcompile.compile_kernel(_kernel()) == "inner"
            raise RuntimeError("body failed")
        assert rcompile.compile_kernel(_kernel()) == "outer"
    assert rcompile._compiler_override.get() is None


def test_another_thread_does_not_see_the_scope():
    seen = []
    with rcompile.use_compiler(lambda kernel, **_: "stand-in"):
        worker = threading.Thread(
            target=lambda: seen.append(rcompile._compiler_override.get())
        )
        worker.start()
        worker.join()
    assert seen == [None]
