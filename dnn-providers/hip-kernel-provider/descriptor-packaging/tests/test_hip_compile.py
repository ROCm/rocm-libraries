"""Unit tests for hkp_pack.hip_compile: the compile command, the dependency file and
the hip code identity."""

import sys

import pytest

from hkp_pack.errors import HkpPackError
from hkp_pack.hip_compile import (
    _hip_compile_command,
    _hip_compile_options,
    compile_hip_variant,
    read_dependency_file,
)


_COMPILER = "/usr/bin/clang++"
_SOURCE = "/src/kernel.hip"
_ARCH = "gfx942"
_OUT = "/out/kernel.co"


def _cmd(build=None, hip_path=None, device_lib_path=None):
    return _hip_compile_command(
        _COMPILER, _SOURCE, _ARCH, build or {}, _OUT, hip_path, device_lib_path
    )


class TestDefaultOptimisation:
    def test_default_O3_when_no_opt_flag(self):
        cmd = _cmd()
        assert "-O3" in cmd

    def test_authored_O2_suppresses_default(self):
        cmd = _cmd({"flags": ["-O2"]})
        assert "-O2" in cmd
        assert "-O3" not in cmd

    def test_authored_O0_suppresses_default(self):
        cmd = _cmd({"flags": ["-O0"]})
        assert "-O0" in cmd
        assert "-O3" not in cmd


class TestPathFlags:
    def test_hip_path_present_when_given(self):
        cmd = _cmd(hip_path="/opt/rocm")
        assert "--hip-path=/opt/rocm" in cmd

    def test_hip_path_absent_when_none(self):
        cmd = _cmd(hip_path=None)
        assert not any("--hip-path" in c for c in cmd)

    def test_device_lib_path_present_when_given(self):
        cmd = _cmd(device_lib_path="/opt/rocm/amdgcn/bitcode")
        assert "--hip-device-lib-path=/opt/rocm/amdgcn/bitcode" in cmd

    def test_device_lib_path_absent_when_none(self):
        cmd = _cmd(device_lib_path=None)
        assert not any("--hip-device-lib-path" in c for c in cmd)


class TestDefines:
    def test_string_define(self):
        cmd = _cmd({"defines": {"FOO": "bar"}})
        assert "-DFOO=bar" in cmd

    def test_bool_true_define(self):
        cmd = _cmd({"defines": {"ENABLE": True}})
        assert "-DENABLE=1" in cmd

    def test_bool_false_define(self):
        cmd = _cmd({"defines": {"DISABLE": False}})
        assert "-DDISABLE=0" in cmd


class TestCommandStructure:
    def test_compiler_is_first(self):
        cmd = _cmd()
        assert cmd[0] == _COMPILER

    def test_offload_device_only_and_x_hip(self):
        cmd = _cmd()
        assert "--offload-device-only" in cmd
        assert "-x" in cmd
        idx = cmd.index("-x")
        assert cmd[idx + 1] == "hip"

    def test_offload_arch(self):
        cmd = _cmd()
        assert f"--offload-arch={_ARCH}" in cmd

    def test_cuid_none_pinned(self):
        cmd = _cmd()
        assert "-fuse-cuid=none" in cmd

    def test_source_and_output_at_end(self):
        cmd = _cmd()
        assert cmd[-3:] == [_SOURCE, "-o", _OUT]


class TestDependencyFileRequest:
    def test_requested_through_xclang_before_the_source(self):
        cmd = _hip_compile_command(
            _COMPILER, _SOURCE, _ARCH, {}, _OUT, dependency_file="/out/kernel.d"
        )
        assert cmd[-11:-3] == [
            "-Xclang",
            "-dependency-file",
            "-Xclang",
            "/out/kernel.d",
            "-Xclang",
            "-MT",
            "-Xclang",
            "target",
        ]
        assert cmd[-3:] == [_SOURCE, "-o", _OUT]

    def test_absent_without_a_dependency_file(self):
        assert "-dependency-file" not in _cmd()


@pytest.mark.quick
class TestIdentityOptions:
    def test_options_are_the_command_without_toolchain_input_or_output(self):
        build = {"flags": ["-std=c++17"], "defines": {"A": 1}}
        cmd = _hip_compile_command(
            _COMPILER,
            _SOURCE,
            _ARCH,
            build,
            _OUT,
            hip_path="/opt/rocm",
            device_lib_path="/opt/rocm/amdgcn/bitcode",
        )
        options = _hip_compile_options(_ARCH, build)
        assert [
            a
            for a in cmd[1:-3]
            if not a.startswith(("--hip-path=", "--hip-device-lib-path="))
        ] == options


@pytest.mark.quick
class TestReadDependencyFile:
    def test_continuations_and_escaped_spaces(self, tmp_path):
        dep = tmp_path / "k.d"
        dep.write_text(
            "target: /src/k.cpp \\\n  /src/with\\ space/a.hpp \\\n  rel/b.hpp\n",
            encoding="utf-8",
        )
        assert read_dependency_file(dep) == [
            "/src/k.cpp",
            "/src/with space/a.hpp",
            "rel/b.hpp",
        ]

    def test_a_file_naming_no_rule_is_an_error(self, tmp_path):
        dep = tmp_path / "k.d"
        dep.write_text("nothing here\n", encoding="utf-8")
        with pytest.raises(HkpPackError, match="names no rule"):
            read_dependency_file(dep)


# A compiler stand-in: writes an object whose bytes depend on SALT (a different
# compiler build) and the dependency file clang would, listing HEADERS beside the
# source. Optionally writes no dependency file, as a compiler ignoring the request.
_STUB = r"""
import os
import sys

SALT = {salt!r}
HEADERS = {headers!r}
WRITE_DEPENDENCIES = {write_dependencies!r}

args = sys.argv[1:]
oi = args.index("-o")
with open(args[oi + 1], "wb") as fh:
    fh.write(SALT.encode())
if WRITE_DEPENDENCIES:
    dep = args[args.index("-dependency-file") + 2]
    source = args[oi - 1]
    folder = os.path.dirname(source)
    with open(dep, "w", encoding="utf-8") as fh:
        fh.write("target: " + source)
        for header in HEADERS:
            fh.write(" \\" + chr(10) + "  " + os.path.join(folder, header))
        fh.write(chr(10))
"""


def _stub_compiler(tmp_path, name, *, salt, headers=(), write_dependencies=True):
    script = tmp_path / f"{name}.py"
    script.write_text(
        _STUB.format(
            salt=salt, headers=list(headers), write_dependencies=write_dependencies
        ),
        encoding="utf-8",
    )
    if sys.platform == "win32":
        launcher = tmp_path / f"{name}.bat"
        launcher.write_text(
            f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8"
        )
    else:
        launcher = tmp_path / name
        launcher.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
        )
        launcher.chmod(0o755)
    return str(launcher)


def _root(tmp_path):
    root = tmp_path / "root"
    (root / "k").mkdir(parents=True)
    (root / "k" / "kernel.cpp").write_text(
        '#include "contract.hpp"\n', encoding="utf-8"
    )
    (root / "k" / "contract.hpp").write_text("constexpr int N = 1;\n", encoding="utf-8")
    return root


def _identity(compiler, root, out_dir, build=None, arch=_ARCH):
    co, observations = compile_hip_variant(
        compiler, root, "k", "kernel.cpp", build or {}, arch, out_dir
    )
    assert co.is_file()
    # The dependency file is read and removed; only the object stays.
    assert not co.with_suffix(".d").exists()
    return observations["code_object_identity"]


@pytest.mark.quick
class TestHipCodeIdentity:
    def test_another_compiler_moves_the_bytes_and_keeps_the_identity(self, tmp_path):
        root = _root(tmp_path)
        old = _stub_compiler(tmp_path, "old", salt="old", headers=["contract.hpp"])
        new = _stub_compiler(tmp_path, "new", salt="new", headers=["contract.hpp"])
        first = _identity(old, root, tmp_path / "a")
        assert _identity(new, root, tmp_path / "b") == first
        assert len(first) == 64 and all(c in "0123456789abcdef" for c in first)

    def test_an_included_header_edit_moves_the_identity(self, tmp_path):
        root = _root(tmp_path)
        compiler = _stub_compiler(tmp_path, "cc", salt="s", headers=["contract.hpp"])
        before = _identity(compiler, root, tmp_path / "a")
        (root / "k" / "contract.hpp").write_text(
            "constexpr int N = 2;\n", encoding="utf-8"
        )
        assert _identity(compiler, root, tmp_path / "b") != before

    def test_a_file_the_source_does_not_include_is_no_part_of_it(self, tmp_path):
        root = _root(tmp_path)
        compiler = _stub_compiler(tmp_path, "cc", salt="s", headers=["contract.hpp"])
        before = _identity(compiler, root, tmp_path / "a")
        (root / "k" / "unrelated.hpp").write_text("int x;\n", encoding="utf-8")
        assert _identity(compiler, root, tmp_path / "b") == before

    def test_source_options_and_arch_move_the_identity(self, tmp_path):
        root = _root(tmp_path)
        compiler = _stub_compiler(tmp_path, "cc", salt="s", headers=["contract.hpp"])
        base = _identity(compiler, root, tmp_path / "a")
        assert _identity(compiler, root, tmp_path / "b", arch="gfx950") != base
        assert (
            _identity(compiler, root, tmp_path / "c", build={"defines": {"A": 1}})
            != base
        )
        (root / "k" / "kernel.cpp").write_text(
            '#include "contract.hpp"\nint y;\n', encoding="utf-8"
        )
        assert _identity(compiler, root, tmp_path / "d") != base

    def test_a_compile_writing_no_dependency_file_is_an_error(self, tmp_path):
        root = _root(tmp_path)
        compiler = _stub_compiler(tmp_path, "cc", salt="s", write_dependencies=False)
        with pytest.raises(HkpPackError, match="wrote no dependency file"):
            compile_hip_variant(
                compiler, root, "k", "kernel.cpp", {}, _ARCH, tmp_path / "out"
            )


def test_a_real_compile_lists_user_headers_only(tmp_path, hip_compiler, hip_path):
    """The real compiler honours the request under --offload-device-only and lists
    the user header but not the HIP runtime's, so the identity moves with the
    header and not with the toolchain's headers."""
    root = tmp_path / "root"
    (root / "k").mkdir(parents=True)
    (root / "k" / "contract.hpp").write_text(
        "#pragma once\nconstexpr int N = 1;\n", encoding="utf-8"
    )
    (root / "k" / "kernel.cpp").write_text(
        '#include "contract.hpp"\n#include <hip/hip_runtime.h>\n'
        'extern "C" __global__ void K(int* out) { out[0] = N; }\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    co, observations = compile_hip_variant(
        hip_compiler, root, "k", "kernel.cpp", {}, "gfx942", out_dir, hip_path=hip_path
    )
    first = observations["code_object_identity"]
    (root / "k" / "contract.hpp").write_text(
        "#pragma once\nconstexpr int N = 2;\n", encoding="utf-8"
    )
    _co, observations = compile_hip_variant(
        hip_compiler, root, "k", "kernel.cpp", {}, "gfx942", out_dir, hip_path=hip_path
    )
    assert observations["code_object_identity"] != first
