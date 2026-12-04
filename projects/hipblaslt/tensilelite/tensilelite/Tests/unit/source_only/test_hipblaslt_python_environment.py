# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

_HIPBLASLT_ROOT = Path(__file__).resolve().parents[5]
_CMAKE_HELPER = _HIPBLASLT_ROOT / "cmake" / "hipblaslt_python.cmake"
_CODEGEN_HELPER = _HIPBLASLT_ROOT / "tensilelite" / "cmake" / "hipblaslt_codegen.cmake"


def _configured_environment(
    tmp_path: Path, *, therock: bool, version: str = "10.1.0.dev0+abcdef"
) -> str:
    script = tmp_path / "environment.cmake"
    script.write_text(
        "\n".join(
            [
                f'set(HIPBLASLT_ENABLE_THEROCK {"ON" if therock else "OFF"})',
                'set(hip_VERSION "7.2.53211")',
                'set(HIPBLASLT_BUILD_ROCM_ROOT "/graph/rocm")',
                f'set(HIPBLASLT_BUILD_ROCM_VERSION "{version}")',
                'set(HIPBLASLT_TENSILELITE_WHEEL_ROOT "/build/tensilelite-wheel")',
                'set(hipblaslt_SOURCE_DIR "/src/hipblaslt")',
                f'include("{_CMAKE_HELPER.as_posix()}")',
                "hipblaslt_tensilelite_python_environment(environment)",
                'message(STATUS "environment=${environment}")',
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["cmake", "-P", str(script)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout + result.stderr


def _configured_codegen_command(tmp_path: Path) -> str:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "CMakeLists.txt").write_text(
        "\n".join(
            [
                "cmake_minimum_required(VERSION 3.25)",
                "project(codegen_command NONE)",
                'set(Python3_EXECUTABLE "/fallback/python")',
                'set(HIPBLASLT_PYTHON_COMMAND "configured-python" "--sentinel")',
                'set(HIPBLASLT_PYTHON_DEPS "")',
                f'set(HIPBLASLT_CODEGEN_ROOT "{(_HIPBLASLT_ROOT / "tensilelite").as_posix()}")',
                f'include("{_CODEGEN_HELPER.as_posix()}")',
                "create_device_library(",
                f'  LOGIC_PATH "{(_HIPBLASLT_ROOT / "library").as_posix()}"',
                f'  OUTPUT_DIR "{(tmp_path / "output").as_posix()}"',
                '  CXX_COMPILER "/compiler"',
                "  ARCHES gfx942",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["cmake", "-S", str(source_dir), "-B", str(tmp_path / "build")],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout + result.stderr


def _build_codegen_with_configured_dependency(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    ready_stamp = tmp_path / "python-environment-ready"
    runner = tmp_path / "configured_python.py"
    runner.write_text(
        "\n".join(
            [
                "from pathlib import Path",
                f'ready_stamp = Path(r"{ready_stamp}")',
                "if not ready_stamp.exists():",
                '    raise SystemExit("configured Python dependency was not built")',
            ]
        ),
        encoding="utf-8",
    )
    (source_dir / "CMakeLists.txt").write_text(
        "\n".join(
            [
                "cmake_minimum_required(VERSION 3.25)",
                "project(codegen_dependency NONE)",
                "add_custom_target(_rocisa)",
                "add_custom_command(",
                f'  OUTPUT "{ready_stamp.as_posix()}"',
                f'  COMMAND "${{CMAKE_COMMAND}}" -E touch "{ready_stamp.as_posix()}"',
                ")",
                "add_custom_target(configured-python-dependency",
                f'  DEPENDS "{ready_stamp.as_posix()}"',
                ")",
                f'set(HIPBLASLT_PYTHON_COMMAND "{sys.executable}" "{runner.as_posix()}")',
                'set(HIPBLASLT_PYTHON_DEPS "configured-python-dependency")',
                f'set(HIPBLASLT_CODEGEN_ROOT "{(_HIPBLASLT_ROOT / "tensilelite").as_posix()}")',
                f'include("{_CODEGEN_HELPER.as_posix()}")',
                "create_device_library(",
                f'  LOGIC_PATH "{(_HIPBLASLT_ROOT / "library").as_posix()}"',
                f'  OUTPUT_DIR "{(tmp_path / "output").as_posix()}"',
                '  CXX_COMPILER "/compiler"',
                "  ARCHES gfx942",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    build_dir = tmp_path / "build"
    subprocess.run(
        ["cmake", "-S", str(source_dir), "-B", str(build_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    return subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "tensilelite-device-libraries"],
        capture_output=True,
        text=True,
    )


def test_therock_environment_marks_the_adapter_and_passes_a_real_version(tmp_path):
    environment = _configured_environment(tmp_path, therock=True)

    assert "TENSILELITE_ROCM_ADAPTER=therock-ci" in environment
    assert "THEROCK_PACKAGE_VERSION=10.1.0.dev0+abcdef" in environment
    assert "ROCM_PATH=" not in environment
    assert "TENSILELITE_ROCM_VERSION" not in environment


def test_therock_environment_without_a_version_still_marks_the_adapter(tmp_path):
    environment = _configured_environment(tmp_path, therock=True, version="")

    assert "TENSILELITE_ROCM_ADAPTER=therock-ci" in environment
    assert "THEROCK_PACKAGE_VERSION" not in environment


@pytest.mark.parametrize("therock", [True, False])
def test_generator_environment_carries_the_hip_version(tmp_path, therock):
    # A TheRock build has no /opt/rocm, ROCM_PATH or HIP_PATH for
    # tensilelite.Toolchain.Component to search when it is imported, so the
    # version must come from the configure, as in develop's command.
    environment = _configured_environment(tmp_path, therock=therock)

    assert "ROCM_VERSION=7.2.53211" in environment


def test_standalone_environment_retains_selected_rocm_path(tmp_path):
    environment = _configured_environment(tmp_path, therock=False)

    assert "ROCM_PATH=/graph/rocm" in environment
    assert "TENSILELITE_ROCM_ADAPTER" not in environment
    assert "THEROCK_PACKAGE_VERSION=" not in environment
    assert "TENSILELITE_ROCM_VERSION" not in environment


@pytest.mark.parametrize("therock", [True, False])
def test_codegen_imports_tensilelite_from_the_unpacked_wheel(tmp_path, therock):
    environment = _configured_environment(tmp_path, therock=therock)
    python_path = environment.split("PYTHONPATH=", 1)[1].split(";", 1)[0]

    entries = python_path.split("$<SEMICOLON>" if os.name == "nt" else ":")
    assert entries[0].endswith("/scripts/generator-bootstrap")
    assert entries[1] == "/build/tensilelite-wheel"
    # Nothing from the source tree may shadow the wheel's tensilelite package.
    source_entries = [entry for entry in entries if entry.startswith("/src/hipblaslt")]
    assert source_entries == []


@pytest.mark.skipif(shutil.which("ninja") is None, reason="needs Ninja")
def test_wheel_launcher_selects_tools_runtime_and_python_packages(tmp_path):
    source = tmp_path / "source"
    build = tmp_path / "build"
    source.mkdir()
    sdk = tmp_path / "selected hip"
    compiler_bin = tmp_path / "selected compiler" / "bin"
    ambient_bin = tmp_path / "ambient bin"
    hip_bin = sdk / "bin"
    native_dirs = [tmp_path / name for name in ("rocisa", "tensilelite host", "origami")]
    ambient_lib = tmp_path / "ambient lib"
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site_packages = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    (site_packages / "conflicting_editable.pth").write_text(
        "import conflicting_editable\n", encoding="utf-8"
    )
    (site_packages / "conflicting_editable.py").write_text(
        """import sys
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace

def find_spec(fullname, path=None, target=None):
    if fullname in ("tensilelite", "rocisa"):
        return PathFinder.find_spec(fullname, [str(Path(__file__).parent / "editable")])

sys.meta_path.insert(0, SimpleNamespace(find_spec=find_spec))
""",
        encoding="utf-8",
    )
    for package, selected_root in (
        ("tensilelite", build / "tensilelite-wheel"),
        ("rocisa", tmp_path),
    ):
        for root, marker in ((selected_root, "selected"), (site_packages / "editable", "ambient")):
            package_dir = root / package
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / "__init__.py").write_text(f"MARKER = {marker!r}\n", encoding="utf-8")
    (site_packages / "other_dependency.py").write_text("MARKER = 'ambient'\n", encoding="utf-8")
    suffix = ".exe" if os.name == "nt" else ""
    tools = [hip_bin / ("clang" + suffix), compiler_bin / ("clang++" + suffix)]
    for tool in (*tools, ambient_bin / tools[0].name, ambient_bin / tools[1].name):
        tool.parent.mkdir(parents=True, exist_ok=True)
        tool.touch(mode=0o755)
    probe = source / "probe.py"
    result_file = tmp_path / "paths.json"
    probe.write_text(
        """import json, os, shutil, subprocess, sys
from pathlib import Path
import other_dependency, rocisa, tensilelite

output, *names = sys.argv[1:]
probe = (
    "import json, tensilelite, rocisa, other_dependency; "
    "print(json.dumps([tensilelite.MARKER, rocisa.MARKER, other_dependency.MARKER]))"
)
Path(output).write_text(json.dumps({
    "tools": [shutil.which(name) for name in names],
    "runtime": os.environ.get(
        "PATH" if os.name == "nt" else "LD_LIBRARY_PATH", ""
    ).split(os.pathsep),
    "packages": [tensilelite.MARKER, rocisa.MARKER, other_dependency.MARKER],
    "worker_packages": json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True)),
}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    rocisa, host, origami = native_dirs
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.25)
project(wheel_launcher NONE)
set(HIPBLASLT_ENABLE_DEVICE ON)
set(hip_DIR "{(sdk / 'lib/cmake/hip').as_posix()}")
set(CMAKE_CXX_COMPILER "{tools[1].as_posix()}")
set(Python3_EXECUTABLE "{python.as_posix()}")
set(hipblaslt_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}")
set(ENV{{PATH}} "{ambient_bin.as_posix()}")
set(ENV{{LD_LIBRARY_PATH}} "{ambient_lib.as_posix()}")
add_library(_rocisa SHARED IMPORTED)
set_property(TARGET _rocisa PROPERTY IMPORTED_LOCATION "{(rocisa / 'native').as_posix()}")
add_library(tensilelite-host SHARED IMPORTED)
set_property(TARGET tensilelite-host PROPERTY IMPORTED_LOCATION "{(host / 'native').as_posix()}")
add_library(roc::origami SHARED IMPORTED)
set_property(TARGET roc::origami PROPERTY IMPORTED_LOCATION "{(origami / 'native').as_posix()}")
include("{_CMAKE_HELPER.as_posix()}")
hipblaslt_configure_tensilelite_python("")
add_custom_target(probe
    COMMAND ${{HIPBLASLT_PYTHON_COMMAND}}
        "{probe.as_posix()}" "{result_file.as_posix()}" {tools[0].name} {tools[1].name}
    VERBATIM)
""",
        encoding="utf-8",
    )
    for command in (
        ["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja"],
        ["cmake", "--build", str(build), "--target", "probe"],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    observed = json.loads(result_file.read_text(encoding="utf-8"))
    assert observed["packages"] == ["selected", "selected", "ambient"]
    assert observed["worker_packages"] == observed["packages"]
    assert tuple(map(Path, observed["tools"])) == tuple(tools)
    runtime = [Path(path) for path in observed["runtime"]]
    if os.name == "nt":
        assert runtime == [hip_bin, compiler_bin, *native_dirs, ambient_bin]
    else:
        assert runtime == [*native_dirs, ambient_lib]


def test_device_codegen_uses_the_configured_python_command(tmp_path):
    output = _configured_codegen_command(tmp_path)

    assert "configured-python --sentinel -m tensilelite create-library" in output
    assert "/fallback/python" not in output


def test_device_codegen_builds_the_configured_python_dependency(tmp_path):
    result = _build_codegen_with_configured_dependency(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
