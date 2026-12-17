# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The measured table of ``-mllvm`` options each compiler accepts, and the
check that keeps an option the loaded compiler does not know away from COMGR.

Most tests run in this process and need no COMGR: every public compile entry
point is called with the loaded compiler's identity pinned to one the table
records as refusing the option, and must refuse before COMGR is reached.

LLVM's option parser exits the whole process on an unknown option, so the
tests that compile with the real loaded compiler do it in a child process: a
regression that lets the option through ends the child, and the test reports
it instead of pytest dying.

Whether the committed answers match the loaded compiler is the CTest gate
``rocke_compiler_options_reproducibility`` (``tools/gen_compiler_options.py
--check``), not a test here.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import subprocess
import textwrap
import warnings
from collections.abc import Callable, Iterator
from unittest import mock

import pytest
from rocke.core.ir import KernelDef, Region
import rocke.helpers.compile as compile_helpers
from rocke.helpers.compile import (
    KernelModule,
    accepted_comgr_options,
    comgr_isa_name,
    comgr_options_for_kernel,
    compile_kernel,
    compile_module,
    lower_kernel_for_comgr,
)
from rocke.runtime import CompilerOptionNotAccepted, comgr
from rocke.runtime import compiler_options as table
from rocke.runtime.comgr import (
    CompilerInfo,
    build_hsaco_from_llvm_ir,
    build_hsaco_from_llvm_modules,
)
from rocke.tests.subprocess_launcher import rocke_python_command, rocke_subprocess_env

OPTION = "-amdgpu-mfma-vgpr-form"
ISA = "amdgcn-amd-amdhsa--gfx942"
# Where the loader reports it mapped COMGR. Only forwarded as text, never opened.
MAPPED_COMGR = "rocm/lib/libamd_comgr.so"


def _compiler(*version: int) -> CompilerInfo:
    """A compiler identity as ``loaded_compiler_info`` reports one."""
    return CompilerInfo(
        llvm_version=version or None,
        source="LLVMGetVersion",
        requested_comgr="libamd_comgr.so",
        comgr_path=MAPPED_COMGR,
        query_library_path=None,
    )


def _measured_major(accepted: bool) -> int:
    """An LLVM major whose committed answer for OPTION is ``accepted``."""
    for major, answer in table.measured_answers()[OPTION].items():
        if answer.accepted is accepted:
            return major
    pytest.fail(f"the table has no LLVM version that {accepted=} for {OPTION}")


def _vgpr_form_kernel(name: str) -> KernelDef:
    """An empty kernel that asks for VGPR-form MFMAs, so it needs OPTION."""
    kernel = KernelDef(name, [], Region("entry"))
    kernel.attrs["mfma_vgpr_form"] = True
    return kernel


def _empty_ir(name: str) -> str:
    return f"define amdgpu_kernel void @{name}() {{\n  ret void\n}}\n"


# --- the table ------------------------------------------------------------------


def test_table_answers_are_measured_facts() -> None:
    answers = table.measured_answers()
    assert OPTION in answers
    for name, column in answers.items():
        assert column, f"{name} has no measured compiler"
        for major, answer in column.items():
            assert answer == table.lookup(name, major)
            assert answer.verified_on.startswith(f"LLVM {major}.")
            # A refusal carries the compiler's own words; an acceptance none.
            assert bool(answer.evidence) is not answer.accepted, (name, major)


def test_committed_file_is_what_format_table_writes() -> None:
    """The tool writes with format_table, so a regenerated table differs from
    the committed one only where a measurement changed."""
    text = table.TABLE_PATH.read_text(encoding="utf-8")
    assert table.format_table(table.parse_table(text)) == text
    assert table.parse_table(text) == table.measured_answers()


def _committed_with(old: str, new: str) -> str:
    """The committed table text with its first ``old`` replaced by ``new``."""
    text = table.TABLE_PATH.read_text(encoding="utf-8")
    assert old in text
    return text.replace(old, new, 1)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            table.SCHEMA,
            "rocke.compiler_options/v0",
            (
                r"schema='rocke\.compiler_options/v0', expected "
                r"'rocke\.compiler_options/v1'"
            ),
        ),
        # bool("false") is True: a string here must be refused, not read.
        (
            '"accepted": false',
            '"accepted": "false"',
            r"on LLVM 20 accepted='false', expected true or false",
        ),
        (
            '"verified_on": "LLVM 20.0.0"',
            '"verified_on": 20',
            r"on LLVM 20 evidence=.* and verified_on=20, expected strings",
        ),
        (
            '"evidence": ',
            '"reason": ',
            (
                r"on LLVM 20 has missing keys \['evidence'\] and unexpected keys "
                r"\['reason'\]"
            ),
        ),
        # A number would crash the refusal message, which strips the evidence.
        (
            '"evidence": ""',
            '"evidence": 0',
            r"on LLVM 22 evidence=0 and verified_on='LLVM 22\.0\.0', expected strings",
        ),
        ('"20": {', '"llvm20": {', r"has the keys \['llvm20'\], expected LLVM major"),
        # A JSON syntax error names the file too, not only a line and column.
        ('"options": {', '"options": [', r"not valid JSON: "),
    ],
    ids=[
        "schema",
        "accepted_not_bool",
        "verified_on_not_str",
        "key",
        "evidence_not_str",
        "major",
        "json",
    ],
)
def test_parse_table_refuses_a_malformed_table(
    old: str, new: str, message: str
) -> None:
    """Each refusal names the file and the entry that is wrong."""
    with pytest.raises(ValueError, match=message) as err:
        table.parse_table(_committed_with(old, new), source="edited.json")
    assert str(err.value).startswith("edited.json: ")


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (("options",), r"options=\[\], expected an object mapping each option"),
        (
            ("options", OPTION),
            rf"'{OPTION}' is \[\], expected an object keyed by LLVM major",
        ),
        (
            ("options", OPTION, "20"),
            (
                rf"'{OPTION}' on LLVM 20 is \[\], expected an object with the keys "
                "accepted, evidence, verified_on"
            ),
        ),
    ],
    ids=["options", "column", "cell"],
)
def test_parse_table_refuses_a_list_where_an_object_belongs(
    path: tuple[str, ...], message: str
) -> None:
    """Every level of the table must be a JSON object; a list at any level is
    refused with the file and the entry named, not read or indexed."""
    doc = json.loads(table.TABLE_PATH.read_text(encoding="utf-8"))
    parent = doc
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = []
    with pytest.raises(ValueError, match=message) as err:
        table.parse_table(json.dumps(doc), source="edited.json")
    assert str(err.value).startswith("edited.json: ")


def test_parse_table_names_the_committed_file_by_default() -> None:
    with pytest.raises(ValueError) as err:
        table.parse_table(_committed_with(table.SCHEMA, "rocke.compiler_options/v0"))
    assert str(err.value).startswith(f"{table.TABLE_PATH}: ")


# --- the drift the reproducibility gate reports -----------------------------------


def test_column_drift_is_empty_when_the_column_reproduces() -> None:
    committed = table.measured_answers()
    for major in committed[OPTION]:
        measured = {
            option: column[major].accepted
            for option, column in committed.items()
            if major in column
        }
        assert table.column_drift(committed, measured, llvm_major=major) == []


def test_column_drift_reports_a_changed_answer() -> None:
    major = _measured_major(accepted=False)
    drift = table.column_drift(
        table.measured_answers(), {OPTION: True}, llvm_major=major
    )
    assert drift == [
        f"{OPTION} on LLVM {major}: committed accepted=False, measured accepted=True"
    ]


def test_column_drift_reports_a_missing_answer() -> None:
    drift = table.column_drift(
        table.measured_answers(),
        {OPTION: True, "-amdgpu-no-such-option": False},
        llvm_major=999,
    )
    assert drift == [
        f"{OPTION} on LLVM 999: no committed answer",
        "-amdgpu-no-such-option on LLVM 999: no committed answer",
    ]


def test_backend_options_reads_only_mllvm_values() -> None:
    assert table.backend_options(["-O3"]) == ()
    assert table.backend_options(["-O3", "-mllvm", f"{OPTION}=1"]) == (OPTION,)
    # COMGR also takes the joined spelling, and it reaches the same parser.
    assert table.backend_options(["-O3", f"-mllvm={OPTION}=1"]) == (OPTION,)
    with pytest.raises(ValueError, match="'-mllvm' is the last"):
        table.backend_options(["-O3", "-mllvm"])
    with pytest.raises(ValueError, match="'-mllvm=' names no option"):
        table.backend_options(["-O3", "-mllvm="])


@pytest.mark.parametrize(
    "options",
    [
        ["-O3", "-mllvm\0", "-amdgpu-no-such-option"],
        ["-O3\0-mllvm", "-amdgpu-no-such-option"],
    ],
    ids=["mllvm_with_nul", "nul_hides_mllvm"],
)
def test_backend_options_refuses_a_nul_character(options: list[str]) -> None:
    """COMGR loses the text after a NUL, so the names read here would not be
    the ones COMGR sees."""
    with pytest.raises(ValueError, match="contain a NUL character"):
        table.backend_options(options)


def test_the_refusal_is_public_in_rocke_runtime() -> None:
    import rocke.runtime

    assert "CompilerOptionNotAccepted" in rocke.runtime.__all__
    assert CompilerOptionNotAccepted is table.CompilerOptionNotAccepted
    assert issubclass(CompilerOptionNotAccepted, ValueError)


def test_every_exported_name_resolves() -> None:
    """Every name in ``__all__`` of the two modules that export the check is a
    real attribute, so ``from <module> import *`` works."""
    import rocke.runtime

    for module in (table, rocke.runtime):
        missing = [name for name in module.__all__ if not hasattr(module, name)]
        assert missing == [], module.__name__


# --- the check, against the committed answers -------------------------------------


def test_refuses_an_option_the_compiler_does_not_accept() -> None:
    major = _measured_major(accepted=False)
    with pytest.raises(CompilerOptionNotAccepted) as err:
        table.require_accepted(
            ["-O3", "-mllvm", OPTION],
            compiler=_compiler(major, 0, 0),
            needed_by="kernel 'k_vgpr_form'",
        )
    text = str(err.value)
    assert "kernel 'k_vgpr_form'" in text
    assert f"'-mllvm {OPTION}'" in text
    assert f"LLVM {major}.0.0" in text


def test_accepts_an_option_the_compiler_accepts() -> None:
    major = _measured_major(accepted=True)
    table.require_accepted(
        ["-O3", "-mllvm", OPTION], compiler=_compiler(major, 0, 0), needed_by="k"
    )


def test_an_unmeasured_compiler_is_an_error_not_a_guess() -> None:
    with pytest.raises(ValueError, match="not been measured on LLVM 999") as err:
        table.require_accepted(
            ["-mllvm", OPTION], compiler=_compiler(999, 0, 0), needed_by="k"
        )
    assert not isinstance(err.value, CompilerOptionNotAccepted)


def test_an_unmeasured_option_is_an_error_not_a_guess() -> None:
    with pytest.raises(ValueError, match="never been measured"):
        table.require_accepted(
            ["-mllvm", "-amdgpu-no-such-option"],
            compiler=_compiler(_measured_major(accepted=True), 0, 0),
            needed_by="k",
        )


def test_options_without_mllvm_need_no_compiler_identity() -> None:
    table.require_accepted(["-O3"], compiler=_compiler(), needed_by="k")
    with pytest.raises(ValueError, match="LLVM version is unknown"):
        table.require_accepted(["-mllvm", OPTION], compiler=_compiler(), needed_by="k")


# --- the options a kernel implies, without a compiler ---------------------------------


def _kernel_with(**attrs: object) -> KernelDef:
    kernel = KernelDef("k", [], Region("entry"))
    kernel.attrs.update(attrs)
    return kernel


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({}, ["-O3"]),
        ({"mfma_vgpr_form": True}, ["-O3", "-mllvm", OPTION]),
        ({"agpr_alloc": (0, 0)}, ["-O3", "-mllvm", OPTION]),
        ({"agpr_alloc": "0,0"}, ["-O3", "-mllvm", OPTION]),
        ({"agpr_alloc": (0, 256)}, ["-O3"]),
        ({"agpr_alloc": "0"}, ["-O3"]),
    ],
    ids=[
        "default",
        "vgpr_form",
        "zero_agprs",
        "zero_agprs_text",
        "some_agprs",
        "one_bound",
    ],
)
def test_comgr_options_for_kernel_follows_the_kernel_attrs(
    attrs: dict[str, object], expected: list[str]
) -> None:
    assert comgr_options_for_kernel(_kernel_with(**attrs)) == expected


def test_comgr_options_for_kernel_needs_no_compiler() -> None:
    """A host without COMGR still gets the options; only the accepted check
    needs the loaded compiler."""
    kernel = _vgpr_form_kernel("k_vgpr_form")
    with mock.patch.object(comgr, "loaded_compiler_info", return_value=None):
        assert comgr_options_for_kernel(kernel) == ["-O3", "-mllvm", OPTION]
        with pytest.raises(comgr.ComgrError):
            accepted_comgr_options(kernel)


@pytest.mark.parametrize(
    ("arch", "llvm_major", "isa"),
    [
        ("gfx942", None, "amdgcn-amd-amdhsa--gfx942"),
        ("gfx950", 24, "amdgcn-amd-amdhsa--gfx950"),
        ("gfx1100", 20, "amdgcn-amd-amdhsa--gfx1100"),
        ("gfx942:sramecc+:xnack-", 24, "amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-"),
        ("gfx1154-strict:xnack-", 20, "amdgcn-amd-amdhsa--gfx11-generic:xnack-"),
        ("gfx1154-strict:xnack-", 23, "amdgcn-amd-amdhsa--gfx11-generic:xnack-"),
        ("gfx1154-strict:xnack-", 24, "amdgcn-amd-amdhsa--gfx1154:xnack-"),
        ("gfx1154-strict:xnack-", None, "amdgcn-amd-amdhsa--gfx1154:xnack-"),
    ],
)
def test_comgr_isa_name_names_the_compiler_target(
    arch: str, llvm_major: int | None, isa: str
) -> None:
    """The processor keeps its name and features, unless the compiler's lane
    does not accept it: then its generic target (gfx1154 before LLVM 24)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert comgr_isa_name(arch, llvm_major) == isa


# --- every public entry point refuses, in this process ------------------------------


@pytest.fixture
def refusing_compiler_loaded() -> Iterator[CompilerInfo]:
    """Report, for this test, a loaded compiler the table records as refusing
    OPTION.

    The identity is the only thing replaced: nothing reaches COMGR while the
    check holds, so this runs on any host. An entry point that lost its check
    would go on to the real COMGR, and whatever happens there (a compile, a
    ``ComgrError``, or the process ending where the real compiler refuses the
    option) fails the test.
    """
    refusing = _compiler(_measured_major(accepted=False), 0, 0)
    with mock.patch.object(comgr, "loaded_compiler_info", return_value=refusing):
        yield refusing


# Each COMGR entry point, called with a given option list.
_COMGR_CALLS: dict[str, Callable[[list[str]], object]] = {
    "build_hsaco_from_llvm_ir": lambda options: build_hsaco_from_llvm_ir(
        _empty_ir("k"), isa=ISA, options=options
    ),
    "build_hsaco_from_llvm_ir_fresh_process": lambda options: build_hsaco_from_llvm_ir(
        _empty_ir("k"), isa=ISA, options=options, fresh_process=True
    ),
    "build_hsaco_from_llvm_modules": lambda options: build_hsaco_from_llvm_modules(
        [_empty_ir("k_a"), _empty_ir("k_b")], isa=ISA, options=options
    ),
}


# Each public entry point that checks OPTION before COMGR would see it, called
# as a user would, and the name its refusal gives to what is being compiled.
_ENTRY_POINTS: dict[str, tuple[Callable[[], object], str]] = {
    "compile_kernel": (
        lambda: compile_kernel(
            _vgpr_form_kernel("k_vgpr_form"), arch="gfx942", backend="python"
        ),
        "kernel 'k_vgpr_form'",
    ),
    "compile_module": (
        lambda: compile_module(
            KernelModule(
                primary=_vgpr_form_kernel("k_primary"),
                companions={"merge": _vgpr_form_kernel("k_merge")},
            ),
            arch="gfx942",
            backend="python",
        ),
        "KernelModule kernels ['k_primary', 'k_merge']",
    ),
    "lower_kernel_for_comgr": (
        lambda: lower_kernel_for_comgr(
            _vgpr_form_kernel("k_vgpr_form"), arch="gfx942", backend="python"
        ),
        "kernel 'k_vgpr_form'",
    ),
    "accepted_comgr_options": (
        lambda: accepted_comgr_options(_vgpr_form_kernel("k_vgpr_form")),
        "kernel 'k_vgpr_form'",
    ),
    **{
        name: (functools.partial(call, ["-O3", "-mllvm", OPTION]), "this COMGR compile")
        for name, call in _COMGR_CALLS.items()
    },
    "build_hsaco_from_llvm_ir_joined_spelling": (
        functools.partial(
            _COMGR_CALLS["build_hsaco_from_llvm_ir"], ["-O3", f"-mllvm={OPTION}"]
        ),
        "this COMGR compile",
    ),
}


@pytest.mark.parametrize("entry_point", list(_ENTRY_POINTS))
def test_every_entry_point_refuses_before_comgr(
    entry_point: str, refusing_compiler_loaded: CompilerInfo
) -> None:
    call, needed_by = _ENTRY_POINTS[entry_point]
    with pytest.raises(CompilerOptionNotAccepted) as err:
        call()
    text = str(err.value)
    assert text.startswith(f"{needed_by} needs the compiler option '-mllvm {OPTION}'")
    assert refusing_compiler_loaded.describe() in text


@pytest.fixture
def comgr_unreachable() -> Iterator[None]:
    """Fail the test if a compile gets past the option check to COMGR.

    The options the tests below pass would end the process if COMGR read them,
    so the two functions that hand options to COMGR are replaced by a failure.
    """
    reached = AssertionError("the options reached COMGR")
    with (
        mock.patch.object(comgr, "_build_hsaco", side_effect=reached),
        mock.patch.object(comgr, "_build_in_fresh_process", side_effect=reached),
    ):
        yield


@pytest.mark.parametrize("entry_point", list(_COMGR_CALLS))
def test_comgr_entry_points_refuse_a_nul_character(
    entry_point: str, comgr_unreachable: None
) -> None:
    """``-mllvm\\0`` is not the ``-mllvm`` flag here, but COMGR would read it
    as ``-mllvm`` and pass the next option to LLVM's exiting parser."""
    with pytest.raises(ValueError, match="contain a NUL character"):
        _COMGR_CALLS[entry_point](["-O3", "-mllvm\0", "-amdgpu-no-such-option"])


@pytest.mark.parametrize("entry_point", list(_ENTRY_POINTS))
@pytest.mark.parametrize(
    "loaded",
    [None, dataclasses.replace(_compiler(20, 0, 0), llvm_version=None)],
    ids=["comgr_not_loaded", "version_unknown"],
)
def test_an_unqueryable_compiler_is_a_comgr_error_naming_the_options(
    loaded: CompilerInfo | None, entry_point: str, comgr_unreachable: None
) -> None:
    """The answer depends on the loaded compiler's LLVM version, so the error
    points at loading a queryable COMGR, not at an LLVM flavor (which cannot
    answer it)."""
    call, needed_by = _ENTRY_POINTS[entry_point]
    with (
        mock.patch.object(comgr, "loaded_compiler_info", return_value=loaded),
        pytest.raises(comgr.ComgrError) as err,
    ):
        call()
    text = str(err.value)
    assert text.startswith(f"{needed_by} needs the compiler option(s) ['{OPTION}']")
    assert "ROCKE_COMGR_LIB" in text
    assert "flavor" not in text


# --- the child-process environment --------------------------------------------------


def _loaded_compiler() -> CompilerInfo:
    info = comgr.loaded_compiler_info()
    if info is None or info.llvm_version is None:
        pytest.skip("no queryable COMGR library loads on this host")
    return info


@pytest.mark.parametrize(
    ("comgr_path", "expected_lib"),
    [
        (MAPPED_COMGR, MAPPED_COMGR),
        # The loader could not say which file it mapped: the name it was asked for.
        (None, "libamd_comgr.so"),
    ],
    ids=["mapped_path", "requested_name"],
)
def test_comgr_child_env_names_the_loaded_library(
    comgr_path: str | None, expected_lib: str
) -> None:
    loaded = dataclasses.replace(_compiler(20, 0, 0), comgr_path=comgr_path)
    with mock.patch.object(comgr, "loaded_compiler_info", return_value=loaded):
        env = comgr.comgr_child_env({"KEPT": "1", "AMD_COMGR_CACHE": "1"})
    assert env == {
        "KEPT": "1",
        "ROCKE_COMGR_LIB": expected_lib,
        "AMD_COMGR_CACHE": "0",
    }


def test_comgr_child_env_refuses_without_a_loaded_library() -> None:
    with (
        mock.patch.object(comgr, "loaded_compiler_info", return_value=None),
        pytest.raises(comgr.ComgrError, match="COMGR could not be loaded"),
    ):
        comgr.comgr_child_env()


# --- real COMGR, in a child process -------------------------------------------------


def _run_child(body: str) -> subprocess.CompletedProcess:
    script = textwrap.dedent(
        """
        from rocke.runtime import CompilerOptionNotAccepted
        try:
            n = run()
        except CompilerOptionNotAccepted as ex:
            print("REFUSED", ex)
        except ValueError as ex:
            print("UNMEASURED", ex)
        else:
            print("COMPILED", n)
        """
    )
    return subprocess.run(
        rocke_python_command("-c", textwrap.dedent(body) + script),
        capture_output=True,
        text=True,
        env=rocke_subprocess_env(comgr.comgr_child_env()),
        timeout=600,
        check=False,
    )


def _expected_outcome(major: int) -> str:
    answer = table.lookup(OPTION, major)
    if answer is None:
        return "UNMEASURED"
    return "COMPILED" if answer.accepted else "REFUSED"


_KERNEL = """
from rocke.core.ir import KernelDef, Region
from rocke.helpers.compile import compile_kernel

def run():
    kernel = KernelDef("k_vgpr_form", [], Region("entry"))
    kernel.attrs["mfma_vgpr_form"] = True
    return len(compile_kernel(kernel, arch="gfx942", backend="python").hsaco)
"""

_KERNEL_OPTIONS = """
from rocke.core.ir import KernelDef, Region
from rocke.helpers.compile import accepted_comgr_options

def run():
    kernel = KernelDef("k_vgpr_form", [], Region("entry"))
    kernel.attrs["mfma_vgpr_form"] = True
    return len(accepted_comgr_options(kernel))
"""


def _raw_compile(options: list[str]) -> str:
    """A child body that hands ``options`` to the public COMGR entry point."""
    return f"""
from rocke.runtime.comgr import build_hsaco_from_llvm_ir

def run():
    ir = {_empty_ir("k")!r}
    hsaco, _ = build_hsaco_from_llvm_ir(ir, isa={ISA!r}, options={options!r})
    return len(hsaco)
"""


_RAW_COMPILE = _raw_compile(["-O3", "-mllvm", OPTION])
_RAW_COMPILE_JOINED = _raw_compile(["-O3", f"-mllvm={OPTION}"])


@pytest.mark.parametrize(
    "body",
    [_KERNEL, _KERNEL_OPTIONS, _RAW_COMPILE, _RAW_COMPILE_JOINED],
    ids=[
        "compile_kernel",
        "accepted_comgr_options",
        "build_hsaco_from_llvm_ir",
        "joined_mllvm_spelling",
    ],
)
def test_compile_follows_the_table_and_never_exits_the_process(body: str) -> None:
    """On a compiler that accepts the option the kernel compiles as before; on
    one that does not, the compile is refused with the kernel, option and
    compiler named. Either way the process survives to say so."""
    expected = _expected_outcome(_loaded_compiler().llvm_version[0])
    proc = _run_child(body)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.startswith(expected), proc.stdout + proc.stderr
    if expected == "REFUSED":
        assert f"'-mllvm {OPTION}'" in proc.stdout
    if expected == "REFUSED" and body in (_KERNEL, _KERNEL_OPTIONS):
        assert "kernel 'k_vgpr_form'" in proc.stdout
