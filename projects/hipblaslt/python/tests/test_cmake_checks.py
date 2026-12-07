# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CMakeLists.txt's refusals, checked by configuring against a fake hipBLASLt prefix."""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from hipblaslt import _build_info

pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32",
        reason="the same CMake code; the Windows test step has no compiler set up",
    ),
    pytest.mark.skipif(
        not (shutil.which("cmake") and shutil.which("ninja")),
        reason="needs cmake and ninja",
    ),
]

nanobind = pytest.importorskip("nanobind")

_SOURCE = pathlib.Path(__file__).resolve().parents[1]
_ROCM = os.environ.get("ROCM_PATH") or _build_info.ROCM_ROOT
_HEADER = os.path.join(_build_info.INCLUDE_DIR, "hipblaslt", "hipblaslt-version.h")
# The install the bindings were built against, which invoke build puts outside ROCm.
_HIPBLASLT_ROOT = os.path.dirname(_build_info.INCLUDE_DIR)

_CONFIG = """
add_library(roc::hipblaslt {type} IMPORTED)
set_target_properties(roc::hipblaslt PROPERTIES
    IMPORTED_LOCATION "{library}"
    IMPORTED_SONAME "{soname}"
    INTERFACE_INCLUDE_DIRECTORIES "{include}")
"""


def _fake_prefix(root: pathlib.Path, type: str = "SHARED") -> pathlib.Path:
    """A hipBLASLt install with a copy of the real version header and a config that declares
    roc::hipblaslt as a `type` library."""
    include = root / "include"
    (include / "hipblaslt").mkdir(parents=True)
    shutil.copy(_HEADER, include / "hipblaslt")
    config = root / "lib" / "cmake" / "hipblaslt"
    config.mkdir(parents=True)
    library = os.path.join(_build_info.LIB_DIR, _build_info.LIB_NAME)
    (config / "hipblaslt-config.cmake").write_text(
        _CONFIG.format(
            type=type,
            library=library,
            soname=_build_info.LIB_NAME,
            include=include.as_posix(),
        )
    )
    return root


def _configure(
    build: pathlib.Path, *args: str, **env: str
) -> subprocess.CompletedProcess:
    environ = {k: v for k, v in os.environ.items() if k != "ROCM_HOME"}
    return subprocess.run(
        [
            "cmake",
            "-S",
            str(_SOURCE),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nanobind.cmake_dir()}",
            *args,
        ],
        env={**environ, "ROCM_PATH": _ROCM, "hipblaslt_ROOT": _HIPBLASLT_ROOT, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture(scope="module", autouse=True)
def _rocm():
    if not os.path.isdir(
        os.path.join(_ROCM, "lib", "cmake", "hip")
    ) or not os.path.isfile(_HEADER):
        pytest.skip(
            f"no HIP CMake config or hipBLASLt header under {_ROCM}; set ROCM_PATH"
        )


def test_the_real_install_configures(tmp_path):
    out = _configure(tmp_path / "build")
    assert out.returncode == 0, out.stderr[-3000:]


def test_a_hipblaslt_dir_pointing_elsewhere_is_refused(tmp_path):
    fake = _fake_prefix(tmp_path / "other")
    out = _configure(tmp_path / "build", f"-Dhipblaslt_DIR={fake}/lib/cmake/hipblaslt")
    assert (
        out.returncode != 0 and "Point them at one install" in out.stderr
    ), out.stderr[-3000:]


def test_a_hipblaslt_root_cache_variable_elsewhere_is_refused(tmp_path):
    fake = _fake_prefix(tmp_path / "other")
    out = _configure(tmp_path / "build", f"-Dhipblaslt_ROOT={fake}")
    assert out.returncode != 0 and "-Dhipblaslt_ROOT=" in out.stderr, out.stderr[-3000:]


def test_a_static_hipblaslt_is_refused(tmp_path):
    fake = _fake_prefix(tmp_path / "static", type="STATIC")
    out = _configure(tmp_path / "build", hipblaslt_ROOT=str(fake))
    assert (
        out.returncode != 0 and "need a shared libhipblaslt" in out.stderr
    ), out.stderr[-3000:]


def test_a_version_that_doesnt_match_the_package_is_refused(tmp_path):
    out = _configure(tmp_path / "build", "-DSKBUILD_PROJECT_VERSION=0.0.1")
    assert out.returncode != 0 and "doesn't match" in out.stderr, out.stderr[-3000:]
