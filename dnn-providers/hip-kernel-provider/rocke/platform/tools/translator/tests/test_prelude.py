# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The support headers translated sources include from their own directory."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest
from trtest import GOLDEN, ROCKE, TR

sys.path.insert(0, str(TR))
from tr.package import PKG, support_file  # noqa: E402

PRELUDE = TR / "tr" / "prelude" / "rocke_py.hpp"
INCLUDE = ROCKE / "platform" / "cpp" / "include"


def _compiler(name: str) -> str | None:
    exe = shutil.which(name)
    if exe is None and name == "clang++":
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        beside = os.path.join(rocm, "llvm", "bin", "clang++")
        exe = beside if os.access(beside, os.X_OK) else None
    return exe


@pytest.mark.parametrize("name", ["g++", "clang++"])
@pytest.mark.parametrize("header", ["rocke_py.hpp", "rocke_py_adapters.hpp"])
def test_prelude_compiles_alone(name, header):
    """The prelude (rocke_py.hpp and the generic adapters) needs only the
    installed rocKE headers, so a source of any package can include it. (The
    attention backward adapters, rocke_py_adapters_attention_bwd.hpp, need that
    package's module headers, so they are not compiled alone.)"""
    exe = _compiler(name)
    if exe is None:
        pytest.skip(f"no {name}")
    cmd = [exe, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"]
    # the rocKE headers as system headers: only the prelude's own warnings count
    cmd += ["-isystem", str(INCLUDE), "-I", str(PRELUDE.parent), "-x", "c++"]
    cmd += [str(PRELUDE.parent / header)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_prelude_not_in_installed_headers():
    """The prelude ships with the translator, not in cpp/include."""
    assert not list((INCLUDE / "rocke").glob("rocke_py*.hpp"))


def test_support_files_resolve():
    assert support_file("rocke_py.hpp") == str(PRELUDE)
    adapters = support_file("rocke_py_adapters.hpp")
    assert adapters == str(PRELUDE.parent / "rocke_py_adapters.hpp")
    own = support_file("rocke_py_adapters_attention_bwd.hpp")
    assert own == os.path.join(PKG.data_dir, "rocke_py_adapters_attention_bwd.hpp")
    assert support_file("no_such_header.hpp") is None
    # the adapters include the prelude from the same directory, and the
    # package's own adapters include the generic ones
    text = open(adapters).read()
    assert '#include "rocke_py.hpp"' in text
    assert "rocke/rocke_py" not in text
    assert "attn_bwd" not in text and "attention_bwd" not in text
    assert '#include "rocke_py_adapters.hpp"' in open(own).read()


def test_goldens_include_support_by_quoted_name():
    """Every same-directory include of a translated source has a master copy."""
    for golden in sorted(GOLDEN.glob("*.cpp.golden")):
        text = golden.read_text()
        names = re.findall(r'^#include "([^"/]+)"', text, re.M)
        assert "rocke_py.hpp" in names, golden.name
        assert "rocke/rocke_py" not in text, golden.name
        for name in names:
            assert support_file(name), f"{golden.name}: {name}"


_DRIVER_FLAGS = ["-std=c++17", "-Wall", "-Werror", "-fsanitize=address,undefined"]


def _build_driver(tmp_path, body: str) -> str:
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("g++ not available")
    src = tmp_path / "driver.cpp"
    src.write_text('#include "rocke_py_adapters.hpp"\n#include <cstdio>\n' + body)
    out = tmp_path / "driver"
    cmd = [exe, *_DRIVER_FLAGS, "-isystem", str(INCLUDE), "-I", str(PRELUDE.parent)]
    p = subprocess.run(cmd + [str(src), "-o", str(out)], capture_output=True, text=True)
    if p.returncode != 0 and "sanitize" in p.stderr:
        pytest.skip("g++ has no sanitizer runtime")
    assert p.returncode == 0, p.stderr
    return str(out)


def test_own_out_throwing_borrowed_getter_frees_only_the_array(tmp_path):
    """Elements of a borrowed list (static / arena strings) are never freed: a
    getter that throws part-way frees just the array and leaves *out alone."""
    exe = _build_driver(
        tmp_path,
        """
static const char* const kBorrowed[] = {"a", "b", "c"};
int main()
{
    std::vector<int> v{0, 1, 2};
    const char** out = nullptr;
    try
    {
        py_adapt::own_out(v, &out, [](int i) -> const char* {
            if(i == 2)
                throw ckc::ValueError("boom");
            return kBorrowed[i];
        });
        return 2;
    }
    catch(const ckc::Error&)
    {
    }
    if(out != nullptr)
        return 3;
    /* success: every element is the borrowed pointer, the array is the caller's */
    py_adapt::own_out(v, &out, [](int i) -> const char* { return kBorrowed[i]; });
    const bool ok = out != nullptr && out[0] == kBorrowed[0] && out[2] == kBorrowed[2];
    free(out);
    return ok ? 0 : 4;
}
""",
    )
    p = subprocess.run([exe], capture_output=True, text=True)
    assert p.returncode == 0, (p.returncode, p.stderr)


def test_own_out_throwing_owned_getter_frees_strings_and_array(tmp_path):
    """own_str elements are owned_cstr: the ones already built are freed with the
    array when a later element throws (LeakSanitizer fails the run otherwise)."""
    exe = _build_driver(
        tmp_path,
        """
int main()
{
    std::vector<int> v{0, 1, 2, 3};
    const char** out = nullptr;
    try
    {
        py_adapt::own_out(v, &out, [](int i) {
            if(i == 3)
                throw ckc::ValueError("boom");
            return py_adapt::own_str("owned string");
        });
        return 2;
    }
    catch(const ckc::Error&)
    {
    }
    if(out != nullptr)
        return 3;
    /* success: the caller frees each string and the array */
    py_adapt::own_out(v, &out, [](int i) { return py_adapt::own_str(std::to_string(i)); });
    bool ok = out != nullptr;
    for(size_t k = 0; ok && k < v.size(); ++k)
        ok = std::to_string(k) == out[k];
    for(size_t k = 0; k < v.size(); ++k)
        free((void*)out[k]);
    free(out);
    return ok ? 0 : 4;
}
""",
    )
    p = subprocess.run([exe], capture_output=True, text=True)
    assert p.returncode == 0, (p.returncode, p.stderr)


@pytest.mark.parametrize(
    "text",
    [
        "fp16\n",
        "a\tb",
        "x\x01y",
        "it's\n",
        "\x7f",
        "\x85",
        "a\x80\x9fb",
        "back\\slash \r",
        'say "hi" it\'s',
        "plain_ascii",
    ],
)
def test_prelude_repr_matches_python(tmp_path, text):
    exe = _build_driver(
        tmp_path,
        """
int main(int argc, char** argv)
{
    std::string s;
    for(const char* h = argc > 1 ? argv[1] : ""; h[0] && h[1]; h += 2)
        s += static_cast<char>(std::stoi(std::string(h, 2), nullptr, 16));
    std::fputs(py::repr(s).c_str(), stdout);
    return 0;
}
""",
    )
    arg = text.encode("utf-8").hex()
    p = subprocess.run([exe, arg], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout == repr(text)
