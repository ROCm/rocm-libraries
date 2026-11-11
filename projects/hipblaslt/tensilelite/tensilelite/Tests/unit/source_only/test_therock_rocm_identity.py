# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""hipblaslt_resolve_build_rocm_version(): which builds stamp a ROCm identity."""

from pathlib import Path
import shutil
import subprocess

import pytest


pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cmake") is None, reason="needs cmake"),
]

_TENSILELITE_ROOT = Path(__file__).resolve().parents[4]
_PYTHON_CMAKE = _TENSILELITE_ROOT.parent / "cmake" / "hipblaslt_python.cmake"


def _run(tmp_path, *, therock=True, package_version=None):
    lines = [f"set(HIPBLASLT_ENABLE_THEROCK {'ON' if therock else 'OFF'})"]
    if package_version is not None:
        lines.append(f'set(THEROCK_PACKAGE_VERSION "{package_version}")')
    lines += [
        f'include("{_PYTHON_CMAKE.as_posix()}")',
        "hipblaslt_resolve_build_rocm_version(resolved)",
        'message(STATUS "resolved=[${resolved}]")',
    ]
    script = tmp_path / "resolve.cmake"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)


def _resolve_version(tmp_path, **kwargs):
    result = _run(tmp_path, **kwargs)
    assert result.returncode == 0, result.stderr
    assert "CMake Warning" not in result.stderr, result.stderr
    return result.stdout.split("resolved=[", 1)[1].split("]", 1)[0]


@pytest.mark.parametrize(
    "package_version",
    ["7.12.0", "7.12.0rc1", "7.12.0a20261110", "7.12.0.dev0+" + "a" * 40 + ".asan"],
)
def test_therock_forwards_its_package_version(tmp_path, package_version):
    assert _resolve_version(tmp_path, package_version=package_version) == package_version


def test_therock_git_placeholder_is_a_development_build(tmp_path):
    """TheRock's local "git" marker leaves the wheel unstamped."""
    assert _resolve_version(tmp_path, package_version="git") == ""


@pytest.mark.parametrize("package_version", [None, ""])
def test_therock_without_a_package_version_fails(tmp_path, package_version):
    """Once TheRock always passes a version, a missing one means it was lost."""
    result = _run(tmp_path, package_version=package_version)

    assert result.returncode != 0
    assert "requires THEROCK_PACKAGE_VERSION" in " ".join(result.stderr.split())


def test_therock_adhocbuild_warns_and_leaves_the_wheel_unstamped(tmp_path):
    """HOST_ASAN uses ADHOCBUILD as a label, not a ROCm package version."""
    result = _run(tmp_path, package_version="ADHOCBUILD")

    assert result.returncode == 0, result.stderr
    assert "resolved=[]" in result.stdout, result.stdout
    assert "CMake Warning" in result.stderr, result.stderr
    assert "ADHOCBUILD" in result.stderr, result.stderr


def test_therock_leaves_other_invalid_versions_for_metadata_validation(tmp_path):
    assert _resolve_version(tmp_path, package_version="7.12.0foo") == "7.12.0foo"


@pytest.mark.parametrize("package_version", [None, "7.12.0", "ADHOCBUILD"])
def test_standalone_builds_never_stamp_an_identity(tmp_path, package_version):
    assert _resolve_version(tmp_path, therock=False, package_version=package_version) == ""
