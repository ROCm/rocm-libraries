# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""How the library's compile tests apply the platform's compiler-tool policy
(``rocke.tests.compiler_tools``, through ``_compiler_test_utils``).

CPU only. Each error is a real one from the committed option table: a
compiler whose LLVM major the table records as refusing the option
(``CompilerOptionNotAccepted``), or one the table has no answer for (a plain
``ValueError``). These tests pin that a refusal skips, that it fails when
``ROCKE_REQUIRE_COMPILER_TOOLS=1`` requires the tools, and that no other error
is turned into a skip, and the same two outcomes for a missing tool reported
straight to ``require_tools_or_skip``. They also pin that ``compile_or_skip``, the compile
helper of the attention backward tests, applies the same policy to a real
``compile_kernel`` call, that ``compiled_resources``, the GDN/KDA one,
applies it where no ``llvm-objdump`` can read the code object, and that
``require_hip_compiler``, the gate of the HIP compile-route cases, applies it where no
``amdclang++`` is on PATH or where it finds no HIP headers, that its header probe names no
GPU target, and that a probe failure which is not a missing HIP installation raises instead
of skipping.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shlex
import unittest

import pytest
from rocke.core.ir import KernelDef, Op, Region
from rocke.helpers import compile as compile_module
from rocke.runtime import comgr
from rocke.runtime.comgr import CompilerInfo
from rocke.runtime.compiler_options import measured_answers, require_accepted
from rocke.tests.comgr import compile_kernel_or_skip
from rocke.tests.compiler_tools import (
    REQUIRE_COMPILER_TOOLS_ENV,
    require_hip_compiler,
    require_tools_or_skip,
)
from rocke.tests.lanes import BUILD_VARIANT, skip_until_reason

from . import _parallel_compile
from ._attention_bwd_resources import compile_or_skip
from ._compiler_test_utils import (
    skip_where_compiler_refuses_option,
    skip_where_compiler_refuses_processor,
)
from ._gdn_decode_compile import compile_each, compiled_resources

OPTION = "-amdgpu-mfma-vgpr-form"
# How the refusal starts, and how the policy introduces it.
REFUSAL = f"kernel 'probe' needs the compiler option '-mllvm {OPTION}'"
SKIP_REASON = f"loaded compiler cannot build this kernel: {REFUSAL}"
# A missing or refusing tool skips as waiting for the CI test environment.
TOOLS_SKIP = skip_until_reason(BUILD_VARIANT, reason=SKIP_REASON)
MISSING_TOOL = "llvm-objdump not found"


def test_missing_tool_skips(monkeypatch):
    monkeypatch.delenv(REQUIRE_COMPILER_TOOLS_ENV, raising=False)
    expected = skip_until_reason(BUILD_VARIANT, reason=MISSING_TOOL)
    with pytest.raises(unittest.SkipTest, match=f"^{re.escape(expected)}$"):
        require_tools_or_skip(MISSING_TOOL)


def test_missing_tool_fails_where_tools_are_required(monkeypatch):
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "1")
    try:
        with pytest.raises(
            AssertionError,
            match=f"^{REQUIRE_COMPILER_TOOLS_ENV}=1 but {MISSING_TOOL}$",
        ):
            require_tools_or_skip(MISSING_TOOL)
    except unittest.SkipTest as skipped:
        # A skip escaping here would be reported as a skip, not a failure,
        # hiding a helper that lost its fail branch.
        pytest.fail(f"skipped where the tools are required: {skipped}")


def _compiler(llvm_major: int) -> CompilerInfo:
    """A compiler identity as ``loaded_compiler_info`` reports one."""
    return CompilerInfo(
        llvm_version=(llvm_major, 0, 0),
        source="LLVMGetVersion",
        requested_comgr="libamd_comgr.so",
        comgr_path=None,
        query_library_path=None,
    )


def _compile_on(llvm_major: int) -> None:
    """Ask the committed table whether LLVM ``llvm_major`` accepts ``OPTION``,
    as ``compile_kernel`` does before compiling a kernel that needs it."""
    require_accepted(
        ["-O3", "-mllvm", OPTION],
        compiler=_compiler(llvm_major),
        needed_by="kernel 'probe'",
    )


def _refusing_major() -> int:
    """An LLVM major the table records as refusing ``OPTION``."""
    return next(
        major
        for major, answer in measured_answers()[OPTION].items()
        if not answer.accepted
    )


def _unmeasured_major() -> int:
    """An LLVM major newer than every one the table has an answer for."""
    return 1 + max(measured_answers()[OPTION])


def test_refused_option_skips(monkeypatch):
    monkeypatch.delenv(REQUIRE_COMPILER_TOOLS_ENV, raising=False)
    with (
        pytest.raises(unittest.SkipTest, match=f"^{TOOLS_SKIP}"),
        skip_where_compiler_refuses_option(),
    ):
        _compile_on(_refusing_major())


def test_refused_option_fails_where_tools_are_required(monkeypatch):
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "1")
    required = f"^{REQUIRE_COMPILER_TOOLS_ENV}=1 but {SKIP_REASON}"
    with (
        pytest.raises(AssertionError, match=required),
        skip_where_compiler_refuses_option(),
    ):
        _compile_on(_refusing_major())


@pytest.mark.parametrize("required", ["0", "1"])
def test_other_errors_propagate(monkeypatch, required):
    # A compiler the table has no answer for raises a plain ValueError (the
    # base class of the refusal): that is a missing measurement, not a skip.
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with (
        pytest.raises(
            ValueError, match="which has not been measured on LLVM"
        ) as caught,
        skip_where_compiler_refuses_option(),
    ):
        _compile_on(_unmeasured_major())
    assert type(caught.value) is ValueError


def _vgpr_form_kernel() -> KernelDef:
    """An empty kernel that asks for VGPR-form MFMAs, so it needs ``OPTION``."""
    kernel = KernelDef("probe", [], Region("entry"))
    kernel.attrs["mfma_vgpr_form"] = True
    return kernel


@pytest.mark.parametrize(
    ("required", "outcome", "reason"),
    [
        ("0", unittest.SkipTest, f"^{TOOLS_SKIP}"),
        ("1", AssertionError, f"^{REQUIRE_COMPILER_TOOLS_ENV}=1 but {SKIP_REASON}"),
    ],
    ids=["skips", "fails-where-tools-are-required"],
)
def test_compile_or_skip_applies_the_policy(monkeypatch, required, outcome, reason):
    # The loaded compiler's identity, as the option check sees it, is replaced
    # by one the table records as refusing OPTION, so compile_kernel refuses
    # before COMGR on any host.
    refusing = _compiler(_refusing_major())
    monkeypatch.setattr(comgr, "loaded_compiler_info", lambda: refusing)
    monkeypatch.setattr("rocke.tests.comgr.require_comgr_target", lambda arch: None)
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    try:
        with pytest.raises(outcome, match=reason):
            # The Python backend: a helper that lost the refusal must fail here
            # without needing the C++ engine.
            compile_or_skip(_vgpr_form_kernel(), arch="gfx942", backend="python")
    except pytest.skip.Exception as skipped:
        # Any other skip would hide the refusal here, and pytest would report
        # this test as skipped rather than failed.
        pytest.fail(f"compile_or_skip skipped outside the shared policy: {skipped}")


def test_compile_or_skip_raises_other_compile_errors(monkeypatch):
    """A compile error that is not a compiler-option refusal is the kernel's,
    on any compiler: it propagates."""
    import rocke.helpers.compile as hc

    def broken(*a, **kw):
        raise RuntimeError("comgr: link failed")

    monkeypatch.setattr("rocke.tests.comgr.require_comgr_target", lambda arch: None)
    monkeypatch.setattr(hc, "compile_kernel", broken)
    with pytest.raises(RuntimeError, match="link failed"):
        compile_or_skip(_vgpr_form_kernel(), arch="gfx942", backend="python")


# The ValueError rocke.core.arch.target raises for a processor the loaded
# compiler cannot target (the text test_arch_target_identity.py pins).
PROCESSOR_REFUSAL = (
    "the llvm20 compiler does not accept the processor 'gfx1250', and its "
    "arch_specs.json row points at no generic target that compiler accepts -- "
    "compile with an LLVM flavor whose compiler accepts 'gfx1250'"
)


def test_refused_processor_skips(monkeypatch):
    monkeypatch.delenv(REQUIRE_COMPILER_TOOLS_ENV, raising=False)
    with pytest.raises(unittest.SkipTest, match="cannot target this processor"):
        with skip_where_compiler_refuses_processor():
            raise ValueError(PROCESSOR_REFUSAL)


def test_refused_processor_fails_where_tools_are_required(monkeypatch):
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "1")
    with pytest.raises(AssertionError, match=REQUIRE_COMPILER_TOOLS_ENV):
        with skip_where_compiler_refuses_processor():
            raise ValueError(PROCESSOR_REFUSAL)


@pytest.mark.parametrize("required", ["0", "1"])
@pytest.mark.parametrize(
    "message",
    [
        "variant rejected",
        # One of the two phrases alone is not the refusal.
        "the llvm20 compiler does not accept the processor 'gfx1250'",
    ],
)
def test_other_value_errors_propagate_from_the_processor_policy(
    monkeypatch, required, message
):
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with pytest.raises(ValueError, match="variant rejected|does not accept"):
        with skip_where_compiler_refuses_processor():
            raise ValueError(message)


@pytest.mark.parametrize(
    ("required", "outcome", "reason"),
    [
        (
            "0",
            unittest.SkipTest,
            "^"
            + skip_until_reason(
                BUILD_VARIANT, reason="HSACO introspection unavailable: missing tool"
            ),
        ),
        (
            "1",
            AssertionError,
            f"^{REQUIRE_COMPILER_TOOLS_ENV}=1 but HSACO introspection unavailable",
        ),
    ],
    ids=["skips", "fails-where-tools-are-required"],
)
def test_gdn_compiled_resources_applies_the_policy(
    monkeypatch, tmp_path, required, outcome, reason
):
    # The GDN/KDA resource checks compile through COMGR, then read the code
    # object with the llvm-objdump on PATH. An empty PATH is a host without it.
    kernel = KernelDef("probe", [], Region("entry"))
    # Before the parametrized requirement is set: the run's own policy decides
    # whether a host without COMGR skips or fails.
    compile_kernel_or_skip(kernel, arch="gfx950")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with pytest.raises(outcome, match=reason):
        compiled_resources(kernel)


HIPCC_MISSING = "amdclang++ is not on PATH (compile_kernel_via_hip runs it)"


@pytest.mark.parametrize(
    ("required", "outcome", "reason"),
    [
        (
            "0",
            unittest.SkipTest,
            "^" + re.escape(skip_until_reason(BUILD_VARIANT, reason=HIPCC_MISSING)),
        ),
        (
            "1",
            AssertionError,
            "^" + re.escape(f"{REQUIRE_COMPILER_TOOLS_ENV}=1 but {HIPCC_MISSING}"),
        ),
    ],
    ids=["skips", "fails-where-tools-are-required"],
)
def test_require_hip_compiler_applies_the_policy_without_amdclang(
    monkeypatch, tmp_path, required, outcome, reason
):
    # An empty PATH is a host without amdclang++, as the CI test image is.
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with pytest.raises(outcome, match=reason):
        require_hip_compiler()


def test_require_hip_compiler_returns_where_amdclang_is_on_path(monkeypatch, tmp_path):
    # An executable named amdclang++ whose header probe succeeds. Windows finds a
    # command by its PATHEXT extension.
    amdclang = tmp_path / ("amdclang++.bat" if os.name == "nt" else "amdclang++")
    amdclang.write_text("exit 0\n" if os.name == "nt" else "#!/bin/sh\nexit 0\n")
    amdclang.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "1")
    assert require_hip_compiler() is None


def _fake_amdclang(tmp_path, *, stderr="", status=0):
    """An ``amdclang++`` on PATH that appends its arguments to ``args.log``, prints
    ``stderr`` on stderr and exits with ``status``; the arguments of its runs are
    read back by the caller. Windows finds a command by its PATHEXT extension."""
    args = tmp_path / "args.log"
    amdclang = tmp_path / ("amdclang++.bat" if os.name == "nt" else "amdclang++")
    # Shell builtins only: the test's PATH holds nothing but this script.
    amdclang.write_text(
        f'@echo %* >> "{args}"\n'
        + "".join(f"@>&2 echo {line}\n" for line in stderr.splitlines())
        + f"@exit /b {status}\n"
        if os.name == "nt"
        else f'#!/bin/sh\necho "$@" >> "{args}"\n'
        f"printf '%s' {shlex.quote(stderr)} >&2\nexit {status}\n"
    )
    amdclang.chmod(0o755)
    return args


HIP_HEADERS_MISSING = (
    "amdclang++ cannot find the HIP headers the lowered source includes: "
    "fatal error: hip/hip_runtime.h file not found"
)


@pytest.mark.parametrize(
    ("required", "outcome", "reason"),
    [
        (
            "0",
            unittest.SkipTest,
            "^"
            + re.escape(skip_until_reason(BUILD_VARIANT, reason=HIP_HEADERS_MISSING)),
        ),
        (
            "1",
            AssertionError,
            "^"
            + re.escape(f"{REQUIRE_COMPILER_TOOLS_ENV}=1 but {HIP_HEADERS_MISSING}"),
        ),
    ],
    ids=["skips", "fails-where-tools-are-required"],
)
def test_require_hip_compiler_applies_the_policy_without_hip_headers(
    monkeypatch, tmp_path, required, outcome, reason
):
    # An amdclang++ whose preprocessor cannot find <hip/hip_runtime.h>: the host
    # has the compiler and not the HIP SDK.
    message = "fatal error: hip/hip_runtime.h file not found"
    _fake_amdclang(tmp_path, stderr=message + "\n", status=1)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with pytest.raises(outcome, match=reason):
        require_hip_compiler()


def test_the_hip_header_probe_names_no_gpu_target(monkeypatch, tmp_path):
    # The probe preprocesses for the host only: pinning one arch would make every
    # other arch's HIP case depend on whether the compiler accepts that arch.
    args = _fake_amdclang(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "1")
    require_hip_compiler()
    probe = args.read_text().split()
    assert "--offload-host-only" in probe
    assert not [a for a in probe if a.startswith("--offload-arch")]
    assert "--offload-device-only" not in probe


def test_a_missing_hip_installation_reports_every_error_line(monkeypatch, tmp_path):
    # Both diagnostics, without clang's trailing count, are in the skip reason.
    _fake_amdclang(
        tmp_path,
        stderr=(
            "fatal error: 'hip/hip_runtime.h' file not found\n"
            "error: cannot find HIP runtime. Provide its path via --rocm-path\n"
            "2 errors generated.\n"
        ),
        status=1,
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, "0")
    with pytest.raises(unittest.SkipTest) as skipped:
        require_hip_compiler()
    assert (
        "fatal error: 'hip/hip_runtime.h' file not found; "
        "error: cannot find HIP runtime. Provide its path via --rocm-path"
    ) in str(skipped.value)
    assert "errors generated" not in str(skipped.value)


@pytest.mark.parametrize("required", ["0", "1"])
@pytest.mark.parametrize(
    "stderr",
    [
        "clang: error: unable to execute command: Segmentation fault (core dumped)\n"
        "clang: error: clang frontend command failed due to signal (use -v to see invocation)\n"
        "1 error generated.\n",
        "error: unsupported option '--offload-host-only'\n1 error generated.\n",
        "",
        # A host header is not a HIP header, alone or beside a missing HIP one.
        "fatal error: 'stddef.h' file not found\n1 error generated.\n",
        "fatal error: 'hip/hip_runtime.h' file not found\n"
        "clang: error: unable to execute command: Segmentation fault (core dumped)\n"
        "2 errors generated.\n",
    ],
    ids=[
        "crash",
        "unsupported-option",
        "silent",
        "host-header",
        "missing-hip-header-beside-a-crash",
    ],
)
def test_a_probe_failure_that_is_not_a_missing_installation_raises(
    monkeypatch, tmp_path, required, stderr
):
    # Not a fact about the host's HIP installation: a skip would hide a broken
    # compiler, and ROCKE_REQUIRE_COMPILER_TOOLS does not change that.
    _fake_amdclang(tmp_path, stderr=stderr, status=139)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv(REQUIRE_COMPILER_TOOLS_ENV, required)
    with pytest.raises(RuntimeError, match="status 139") as failed:
        require_hip_compiler()
    assert (stderr.strip() or "(no output)") in str(failed.value)


def test_a_batch_reports_each_kernels_failure_on_that_kernel(monkeypatch):
    # One kernel lowers and compiles, one fails to lower, one fails to compile:
    # each outcome names its own kernel, and the failures raise only when their
    # own kernel is asked. One worker, so the compile stand-in applies. The
    # batch is the subject, not an engine: the Python engine lowers it.
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    good = KernelDef("batch_good", [], Region("entry"))
    unlowerable = KernelDef("batch_unlowerable", [], Region("entry", [Op("no.op")]))
    uncompilable = KernelDef("batch_uncompilable", [], Region("entry"))
    compile_kernel_or_skip(good, arch="gfx950")
    compile_one = compile_module.compile_comgr_input

    def compile_or_refuse(comgr_input):
        if comgr_input.kernel_name == uncompilable.name:
            raise comgr.ComgrError("refused")
        return compile_one(comgr_input)

    monkeypatch.setattr(compile_module, "compile_comgr_input", compile_or_refuse)
    monkeypatch.setattr(_parallel_compile, "available_cpus", lambda: 1)
    outcomes = compile_each([good, unlowerable, uncompilable])
    assert [o.kernel_name for o in outcomes] == [
        good.name,
        unlowerable.name,
        uncompilable.name,
    ]
    assert outcomes[0].error is None and outcomes[0].hsaco[:4] == b"\x7fELF"
    with pytest.raises(NotImplementedError, match="no.op"):
        outcomes[1].scratch_bytes()
    with pytest.raises(comgr.ComgrError, match="refused"):
        outcomes[2].scratch_bytes()


def test_a_batch_compiles_in_spawned_workers_and_keeps_its_order(monkeypatch):
    # Two worker processes, started with spawn, compile the batch with the real
    # COMGR: each result lands on its own input, and an input COMGR refuses
    # comes back as its error, sent across the process boundary.
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    first = KernelDef("pool_first", [], Region("entry"))
    second = KernelDef("pool_second", [], Region("entry"))
    compile_kernel_or_skip(first, arch="gfx950")
    inputs = [
        compile_module.lower_kernel_for_comgr(kernel, arch="gfx950")
        for kernel in (first, second)
    ]
    refused = dataclasses.replace(inputs[0], llvm_text="this is not LLVM IR")
    monkeypatch.setattr(_parallel_compile, "available_cpus", lambda: 2)
    results = _parallel_compile.compile_in_workers([inputs[0], refused, inputs[1]])
    (first_hsaco, first_error), (no_hsaco, error), (second_hsaco, second_error) = (
        results
    )
    assert first_error is None and first_hsaco[:4] == b"\x7fELF"
    assert second_error is None and second_hsaco[:4] == b"\x7fELF"
    # Each code object is its own kernel's: its symbol is in it.
    assert b"pool_first" in first_hsaco and b"pool_second" not in first_hsaco
    assert b"pool_second" in second_hsaco and b"pool_first" not in second_hsaco
    assert no_hsaco is None and isinstance(error, comgr.ComgrError), error


class _ErrorThatDoesNotPickle(Exception):
    """An error holding a lambda, which pickle cannot send to the parent."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.callback = lambda: None


def test_a_compile_error_that_cannot_be_sent_back_keeps_its_type_and_text(
    monkeypatch,
):
    # A worker sends each error back by pickling it; one that does not pickle
    # comes back as a RuntimeError naming its type and message, and one that
    # does comes back as itself. One worker, so the compile stand-in applies;
    # the conversion is the same in this process as in a worker.
    sent = ValueError("a picklable refusal")

    def compile_or_raise(comgr_input):
        if comgr_input.kernel_name == "unpicklable":
            raise _ErrorThatDoesNotPickle("a refusal pickle cannot carry")
        raise sent

    monkeypatch.setattr(compile_module, "compile_comgr_input", compile_or_raise)
    monkeypatch.setattr(_parallel_compile, "available_cpus", lambda: 1)
    inputs = [
        compile_module.ComgrInput(name, "", "amdgcn-amd-amdhsa--gfx950", ())
        for name in ("unpicklable", "picklable")
    ]
    (no_hsaco, converted), (also_none, kept) = _parallel_compile.compile_in_workers(
        inputs
    )
    assert no_hsaco is None and also_none is None
    assert type(converted) is RuntimeError
    assert str(converted) == "_ErrorThatDoesNotPickle: a refusal pickle cannot carry"
    assert kept is sent
