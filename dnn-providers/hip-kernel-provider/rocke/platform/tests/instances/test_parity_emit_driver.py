# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""run_emit, the parity emitters' driver (``_emit_common.py`` in
``rocke.assets.platform_parity_dir()``), prints the kernel text's own bytes on
every OS: UTF-8 with LF line ends, whatever newline translation the process's
stdout applies. Windows translates each LF to CRLF, which changed the bytes a
golden digest of an emitter's output hashes. Each case gives the driver a
stdout that translates as Windows does and reads back the bytes it wrote; a
caller that captures the output in a stream of its own gets the text as it is.

Its ll-at-flavors mode builds a config's kernel once and frames the kernel's
lowering at each flavor it is given (rocke.tests.llvm_flavor_frames): each frame holds the bytes an "ll" run at
that flavor prints, a flavor whose lowering raises gets a failure frame, and a
config the builder refuses prints the acknowledgement alone.
"""

from __future__ import annotations

import importlib.util
import io
import sys

import pytest
from rocke.assets import platform_parity_dir
from rocke.core.ir import F32, IRBuilder, KernelDef, PtrType
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import LLVM_FLAVORS, _lower_kernel_to_llvm_python
from rocke.tests.llvm_flavor_frames import (
    LL_AT_FLAVORS_ACKNOWLEDGEMENT,
    LL_AT_FLAVORS_MODE,
    split_llvm_flavor_frames,
)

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


def _run_emit_at_flavors(driver, flavors, build_fn, monkeypatch) -> tuple[int, str]:
    """run_emit in the ll-at-flavors mode at ``flavors``: its exit code and output."""
    captured = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured)
    monkeypatch.setattr(
        sys,
        "argv",
        ["probe_emit.py", "0", LL_AT_FLAVORS_MODE, ",".join(flavors)],
    )
    returncode = driver.run_emit(lambda _index: ("spec", _ARCH), build_fn)
    return returncode, captured.getvalue()


def test_ll_at_flavors_builds_once_and_frames_each_flavors_ll_output(monkeypatch):
    driver = _emit_driver()
    builds = []

    def build(_spec, arch):
        builds.append(arch)
        return _store_kernel()

    flavors = list(LLVM_FLAVORS)
    returncode, output = _run_emit_at_flavors(driver, flavors, build, monkeypatch)
    assert returncode == 0
    assert builds == [_ARCH]
    frames = split_llvm_flavor_frames(output.encode("utf-8"))
    assert list(frames) == flavors
    for flavor in flavors:
        # What an "ll" emitter process told this flavor prints.
        monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
        ll_output = io.StringIO()
        _run_emit("ll", ll_output, monkeypatch)
        assert frames[flavor] == ll_output.getvalue().encode("utf-8")
    assert len(set(frames.values())) > 1, "every flavor lowered to the same text"


def test_a_flavor_whose_lowering_raises_gets_a_failure_frame(monkeypatch, capsys):
    driver = _emit_driver()
    first, failing, *_rest = LLVM_FLAVORS
    lower = driver._native_lower

    def lower_failing_at_one_flavor(kernel, *, arch, llvm_flavor):
        if llvm_flavor == failing:
            raise ValueError(f"no lowering at {llvm_flavor}")
        return lower(kernel, arch=arch, llvm_flavor=llvm_flavor)

    monkeypatch.setattr(driver, "_native_lower", lower_failing_at_one_flavor)
    returncode, output = _run_emit_at_flavors(
        driver, [first, failing], lambda _spec, arch: _store_kernel(), monkeypatch
    )
    assert returncode == 0
    frames = split_llvm_flavor_frames(output.encode("utf-8"))
    assert frames[failing] is None
    assert frames[first]
    assert f"ValueError: no lowering at {failing}" in capsys.readouterr().err


def test_a_refused_config_prints_the_acknowledgement_alone(monkeypatch):
    driver = _emit_driver()

    def refuse(_spec, arch):
        raise ValueError("refused")

    captured = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured)
    monkeypatch.setattr(
        sys, "argv", ["probe_emit.py", "0", LL_AT_FLAVORS_MODE, "llvm20"]
    )
    with pytest.raises(ValueError, match="refused"):
        driver.run_emit(lambda _index: ("spec", _ARCH), refuse)
    assert split_llvm_flavor_frames(captured.getvalue().encode()) == {}


@pytest.mark.parametrize(
    "flavor_argument", [[], [","]], ids=["no-flavor-argument", "a-stray-comma"]
)
def test_ll_at_flavors_without_flavors_is_a_usage_error(
    monkeypatch, capsys, flavor_argument
):
    driver = _emit_driver()
    monkeypatch.setattr(
        sys, "argv", ["probe_emit.py", "0", LL_AT_FLAVORS_MODE, *flavor_argument]
    )
    assert driver.run_emit(lambda _index: ("spec", _ARCH), None) == 2
    captured = capsys.readouterr()
    assert captured.err == f"usage: <config_index> {LL_AT_FLAVORS_MODE} <flavor,...>\n"
    assert captured.out == ""


def test_an_unknown_mode_is_a_usage_error(monkeypatch, capsys):
    driver = _emit_driver()
    monkeypatch.setattr(sys, "argv", ["probe_emit.py", "0", "ll-at-every-flavor"])
    assert driver.run_emit(lambda _index: ("spec", _ARCH), None) == 2
    captured = capsys.readouterr()
    assert captured.err == "unknown mode ll-at-every-flavor\n"
    assert captured.out == ""


def test_output_without_the_acknowledgement_has_no_frames():
    # A bespoke emitter that ignores the mode prints its "ll" text.
    assert split_llvm_flavor_frames(b"config 0") is None


_NOT_A_FRAME_LINE = (
    "split_llvm_flavor_frames failed - line={!r}, expected "
    "'; rocke llvm-flavor <flavor> <IR bytes>' and a newline"
)


@pytest.mark.parametrize(
    ("frame", "refusal"),
    [
        (
            "; rocke llvm-flavor llvm20 99\nshort",
            (
                "split_llvm_flavor_frames failed - IR bytes=5 of flavor 'llvm20', "
                "expected 99"
            ),
        ),
        (
            "; rocke llvm-flavor llvm20\n",
            (
                "split_llvm_flavor_frames failed - byte count='' of flavor "
                "'llvm20', expected a whole number or 'failed'"
            ),
        ),
        ("text", _NOT_A_FRAME_LINE.format(b"text")),
        ("text\n; rocke llvm-flavor llvm20 0\n", _NOT_A_FRAME_LINE.format(b"text")),
        (
            "; rocke llvm-flavor llvm20 0",
            _NOT_A_FRAME_LINE.format(b"; rocke llvm-flavor llvm20 0"),
        ),
        # The message shows the first 80 bytes of a long line: five of the
        # 16-byte pieces.
        (
            "define void @k()" * 8 + "\n",
            _NOT_A_FRAME_LINE.format(("define void @k()" * 5).encode()),
        ),
    ],
    ids=[
        "cut-short",
        "no-byte-count",
        "not-a-frame-line",
        "a-line-before-a-frame",
        "a-frame-line-without-its-end",
        "a-long-line",
    ],
)
def test_a_malformed_frame_is_refused(frame, refusal):
    output = (LL_AT_FLAVORS_ACKNOWLEDGEMENT + frame).encode("utf-8")
    with pytest.raises(ValueError) as refused:
        split_llvm_flavor_frames(output)
    assert str(refused.value) == refusal
