# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""run_emit, the parity emitters' driver (``_emit_common.py`` in
``rocke.assets.platform_parity_dir()``), prints the kernel text's own bytes on
every OS: UTF-8 with LF line ends, whatever newline translation the process's
stdout applies. Windows translates each LF to CRLF, which changed the bytes a
golden digest of an emitter's output hashes. Each case gives the driver a
stdout that translates as Windows does and reads back the bytes it wrote; a
caller that captures the output in a stream of its own gets the text as it is.
"""

from __future__ import annotations

import importlib.util
import io
import sys

import pytest
from rocke.assets import platform_parity_dir
from rocke.core.ir import F32, IRBuilder, KernelDef, PtrType
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

_ARCH = "gfx950"


def _emit_driver():
    """The driver module, loaded from its file as an emitter process loads it."""
    path = platform_parity_dir() / "_emit_common.py"
    spec = importlib.util.spec_from_file_location(
        "_parity_emit_driver_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _store_kernel() -> KernelDef:
    """One store of a constant: a kernel whose text spans many lines."""
    builder = IRBuilder("emit_driver_line_ends")
    out = builder.param("out", PtrType(F32, "global"))
    builder.store(builder.const_f32(1.0), out, builder.const_i32(0))
    builder.ret()
    return builder.kernel


_EXPECTED_TEXT = {
    "ll": lambda kernel: _lower_kernel_to_llvm_python(kernel, arch=_ARCH),
    "ir": serialize,
}


def _run_emit(mode: str, stdout, monkeypatch) -> int:
    kernel = _store_kernel()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "argv", ["probe_emit.py", "0", mode])
    return _emit_driver().run_emit(
        lambda _index: ("spec", _ARCH), lambda _spec, arch: kernel
    )


@pytest.mark.parametrize("mode", sorted(_EXPECTED_TEXT))
def test_an_emitter_writes_lf_where_stdout_translates_newlines(mode, monkeypatch):
    written = io.BytesIO()
    windows_stdout = io.TextIOWrapper(written, encoding="cp1252", newline="\r\n")
    assert _run_emit(mode, windows_stdout, monkeypatch) == 0
    windows_stdout.flush()
    text = _EXPECTED_TEXT[mode](_store_kernel())
    assert text.count("\n") > 1
    assert written.getvalue() == text.encode("utf-8")


@pytest.mark.parametrize("mode", sorted(_EXPECTED_TEXT))
def test_a_captured_stdout_gets_the_text_as_it_is(mode, monkeypatch):
    captured = io.StringIO()
    assert _run_emit(mode, captured, monkeypatch) == 0
    assert captured.getvalue() == _EXPECTED_TEXT[mode](_store_kernel())
