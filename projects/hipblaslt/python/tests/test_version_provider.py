# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The package version's source: the hipBLASLt install a variable names, or /opt/rocm."""

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[1]
    / "skbuild_plugins"
    / "hipblaslt_version_provider.py"
)
_spec = importlib.util.spec_from_file_location("hipblaslt_version_provider", _PATH)
provider = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provider)


def _install(root: Path, minor: int) -> Path:
    header = root / "include" / "hipblaslt" / "hipblaslt-version.h"
    header.parent.mkdir(parents=True)
    header.write_text(
        "#define HIPBLASLT_VERSION_MAJOR 1\n"
        f"#define HIPBLASLT_VERSION_MINOR {minor}\n"
        "#define HIPBLASLT_VERSION_PATCH 0\n"
    )
    return root


def test_the_first_variable_set_decides(tmp_path):
    a, b = _install(tmp_path / "a", 4), _install(tmp_path / "b", 5)
    env = {"hipblaslt_ROOT": str(a), "ROCM_PATH": str(b)}
    assert provider.find_build_root(env, "linux") == a
    assert provider.find_build_root({"ROCM_PATH": str(b)}, "linux") == b


@pytest.mark.parametrize("var", ["hipblaslt_ROOT", "ROCM_PATH", "ROCM_HOME"])
def test_a_variable_naming_no_hipblaslt_is_an_error_not_a_fall_through(tmp_path, var):
    good = _install(tmp_path / "good", 5)
    env = (
        {var: str(tmp_path / "typo"), "ROCM_HOME": str(good)}
        if var != "ROCM_HOME"
        else {var: str(tmp_path / "typo")}
    )
    with pytest.raises(RuntimeError, match=f"{var} is set to"):
        provider.find_version_header(env, "linux")


def test_the_version_comes_from_the_header(tmp_path):
    root = _install(tmp_path / "r", 5)
    header = provider.find_version_header({"ROCM_PATH": str(root)}, "linux")
    assert provider.parse_version_header(header.read_text()) == "1.5.0"
