# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exercise the production artifact handoff and build graph without a GPU SDK.

The wheel is real. The staged fixture builds a loadable CPython extension and
shared backend; small host fixtures stand in for GPU generation and rocisa's API.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import pytest

pytestmark = pytest.mark.unit
_HIPBLASLT = Path(__file__).resolve().parents[5]
_SOURCE = _HIPBLASLT / "tensilelite"
_GENERATOR = _SOURCE / "cmake/TensileLiteGenerator.cmake"
_STAGED_WHEEL = _HIPBLASLT.parent / "hipsparselt/cmake/hipsparselt_tensilelite_wheel.cmake"


def _run(*args, success=True):
    result = subprocess.run(args, capture_output=True, text=True)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def _configure(source, build, *args, success=True):
    return _run("cmake", "-G", "Ninja", "-S", str(source), "-B", str(build), *args, success=success)


def _build(build, target):
    return _run("cmake", "--build", str(build), "--target", target)


@pytest.fixture(scope="module")
def producer(tmp_path_factory):
    source = tmp_path_factory.mktemp("packaged-generator-producer")
    (source / "native.cpp").write_text("int native() { return 1; }\n")
    (source / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.25)
project(generator_producer LANGUAGES CXX)
include(GNUInstallDirs)
set(hipblaslt_SOURCE_DIR "{_HIPBLASLT.as_posix()}")
set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
set(HIPBLASLT_ENABLE_DEVICE OFF)
set(HIPBLASLT_INSTALL_TENSILELITE_TEST_ARTIFACTS OFF)
set(HIPBLASLT_PREPARE_TENSILELITE_GENERATOR ON)
set(hip_VERSION "7.2.0")
set(HIPBLASLT_BUILD_ROCM_ROOT "/selected-sdk")
include("{_HIPBLASLT.as_posix()}/cmake/TensileLiteMetadata.cmake")
hipblaslt_configure_tensilelite_metadata("{_SOURCE.as_posix()}" "${{CMAKE_BINARY_DIR}}/metadata")
include("{_HIPBLASLT.as_posix()}/cmake/TensileLiteWheel.cmake")
hipblaslt_add_tensilelite_release_wheel("{_SOURCE.as_posix()}")
add_library(_rocisa MODULE native.cpp)
set_target_properties(_rocisa PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/native/rocisa")
include("{_HIPBLASLT.as_posix()}/cmake/hipblaslt_python.cmake")
block()
    hipblaslt_configure_tensilelite_python("")
endblock()
""")
    build = source / "build"
    _configure(source, build, "-DCMAKE_CXX_COMPILER=c++")
    _build(build, "all")
    assert (build / "tensilelite-generator/unpacked.stamp").exists()
    return source, build


def _wheel(producer):
    _, build = producer
    manifest = build / "tensilelite-release-wheels/.published"
    return manifest.parent / json.loads(manifest.read_text())["wheel"]


def _rewrite_wheel(source, destination, replacements):
    with zipfile.ZipFile(source) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries.update(replacements)
    with zipfile.ZipFile(destination, "w") as archive:
        for name, content in entries.items():
            if content is not None:
                archive.writestr(name, content)


@pytest.fixture(scope="module")
def staged_native(tmp_path_factory, producer):
    source = tmp_path_factory.mktemp("staged-native-producer")
    (source / "backend.c").write_text("int backend_version(void) { return 1; }\n")
    (source / "native.c").write_text("""\
#include <Python.h>
extern int backend_version(void);
static PyObject *version(PyObject *self, PyObject *args)
{
    return PyLong_FromLong(backend_version());
}
static PyMethodDef methods[] = {
    {"backend_version", version, METH_NOARGS, NULL}, {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_rocisa", NULL, -1, methods};
PyMODINIT_FUNC PyInit__rocisa(void) { return PyModule_Create(&module); }
""")
    (source / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.25)
project(staged_generator LANGUAGES C)
set(CMAKE_INSTALL_LIBDIR lib)
include(GNUInstallDirs)
set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
add_library(stinkytofu SHARED backend.c)
set_target_properties(stinkytofu PROPERTIES VERSION 987.1 SOVERSION 987 WINDOWS_EXPORT_ALL_SYMBOLS ON)
Python3_add_library(_rocisa MODULE WITH_SOABI native.c)
target_link_libraries(_rocisa PRIVATE stinkytofu)
set(hipblaslt_SOURCE_DIR "{_HIPBLASLT.as_posix()}")
set(TENSILELITE_DEVEL_COMPONENT devel)
set(TENSILELITE_METADATA_FILE "{(producer[1] / 'metadata/metadata.json').as_posix()}")
set(HIPBLASLT_PREPARE_TENSILELITE_GENERATOR ON)
include("{_HIPBLASLT.as_posix()}/cmake/hipblaslt_python.cmake")
hipblaslt_install_generator_support()
install(TARGETS _rocisa LIBRARY DESTINATION lib/hipblaslt/rocisa COMPONENT devel)
install(FILES "{_SOURCE.as_posix()}/rocisa/rocisa/__init__.py"
    DESTINATION lib/hipblaslt/rocisa COMPONENT devel)
install(TARGETS stinkytofu
    LIBRARY DESTINATION lib COMPONENT backend
    RUNTIME DESTINATION bin COMPONENT backend)
""")
    build = source / "build"
    _configure(source, build)
    _build(build, "all")
    prefix = source / "original-prefix"
    _run("cmake", "--install", str(build), "--prefix", str(prefix))
    # Compile a replacement independently of the consumer and preserve the
    # original staged extension. Tests only install the new backend component.
    time.sleep(1.05)
    (source / "backend.c").write_text("int backend_version(void) { return 2; }\n")
    _build(build, "stinkytofu")
    return prefix, build


def _configure_staged_consumer(tmp_path, prefix, wheel, *, success=True, staged_wheel=True):
    logic = tmp_path / "logic"
    logic.mkdir()
    (logic / "fixture.yaml").write_text("{}\n")
    (tmp_path / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.25)
project(staged_sparse_consumer NONE)
include("{prefix.as_posix()}/lib/cmake/tensilelite/TensileLiteGenerator.cmake")
tensilelite_prepare_generator(TARGET selected {"WHEEL" if staged_wheel else "WHEEL_MANIFEST"}
    "{wheel.as_posix()}" PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}")
create_device_library(TARGET sparse GENERATOR selected LOGIC_PATH "{logic.as_posix()}"
    OUTPUT_DIR "${{CMAKE_BINARY_DIR}}/out" ARCHES gfx942)
""")
    return _configure(tmp_path, tmp_path / "build", success=success)


def _sanitizer_command(tmp_path, options, runtime, *, success=True):
    """Return the Python command made for a compiler that reports this runtime."""
    compiler = tmp_path / "clang++"
    compiler.write_text(f"#!/bin/sh\necho '\"{runtime.as_posix()}\"' >&2\n")
    compiler.chmod(0o755)
    script = tmp_path / "command.cmake"
    script.write_text(f"""\
cmake_minimum_required(VERSION 3.25)
set(CMAKE_CXX_COMPILER "{compiler.as_posix()}")
set(CMAKE_CXX_COMPILER_ID Clang)
include("{(_SOURCE / 'cmake/hipblaslt_codegen.cmake').as_posix()}")
hipblaslt_make_python_command(command PYTHON_EXECUTABLE python3
    RUNTIME_LIB_DIRS /native {options})
message(STATUS "${{command}}")
""")
    return _run("cmake", "-P", str(script), success=success)


@pytest.mark.skipif(os.name == "nt", reason="the sanitizer runtime lookup is not used on Windows")
@pytest.mark.parametrize("name", ["libclang_rt.ubsan_standalone.so", "libclang_rt.ubsan_standalone-x86_64.so"])
def test_ubsan_generator_finds_the_runtime_without_preloading_it(tmp_path, name):
    runtime = tmp_path / "clang-runtime" / name
    runtime.parent.mkdir()
    runtime.touch()
    command = _sanitizer_command(tmp_path, "UBSAN", runtime)
    assert f"LD_LIBRARY_PATH=/native:{runtime.parent.as_posix()}" in command
    assert "LD_PRELOAD" not in command


@pytest.mark.skipif(os.name == "nt", reason="the sanitizer runtime lookup is not used on Windows")
def test_ubsan_generator_rejects_a_missing_runtime(tmp_path):
    missing = tmp_path / "libclang_rt.ubsan_standalone.so"
    output = _sanitizer_command(tmp_path, "UBSAN", missing, success=False)
    assert "Failed to locate the shared UBSan runtime" in output


@pytest.mark.parametrize("selection", ["wheel", "manifest"])
def test_staged_generator_rejects_an_incompatible_extension(tmp_path, producer, staged_native, selection):
    prefix = tmp_path / "moved prefix"
    shutil.copytree(staged_native[0], prefix, symlinks=True)
    extension = next((prefix / "lib/hipblaslt/rocisa").glob("_rocisa.*"))
    # Keep a real compiled binary, but tag it for a foreign Python ABI. Merely
    # checking that the producer's file exists would accept this staged prefix.
    foreign = extension.with_name(f"_rocisa.foreign-python-abi{extension.suffix}")
    extension.rename(foreign)
    config = prefix / "lib/cmake/tensilelite/tensilelite-generator-support.cmake"
    config.write_text(config.read_text().replace(extension.name, foreign.name))
    wheel = _wheel(producer)
    if selection == "manifest":
        wheel = wheel.parent / ".published"
    output = _configure_staged_consumer(
        tmp_path, prefix, wheel, success=False, staged_wheel=selection == "wheel"
    )
    assert "cannot import the staged _rocisa" in " ".join(output.split())
    assert foreign.name in output


def test_staged_sparse_generation_tracks_a_backend_only_update(tmp_path, producer, staged_native):
    prefix = tmp_path / "moved prefix"
    old_prefix, native_build = staged_native
    shutil.copytree(old_prefix, prefix, symlinks=True)
    extension = next((prefix / "lib/hipblaslt/rocisa").glob("_rocisa.*"))
    original_timestamp = extension.stat().st_mtime_ns
    runtime_dir = prefix / ("bin" if os.name == "nt" else "lib")
    (backend,) = {path.resolve() for path in runtime_dir.glob("*stinkytofu*") if path.is_file()}
    backend_timestamp = backend.stat().st_mtime_ns
    backend_bytes = backend.read_bytes()
    wheel = tmp_path / _wheel(producer).name
    runs = tmp_path / "runs"
    driver = (
        "import sys\nfrom pathlib import Path\nfrom rocisa import backend_version\n"
        f"with Path({str(runs)!r}).open('a') as output:\n"
        "    output.write(f'{sys.argv[1]}:{backend_version()}\\n')\n"
    )
    _rewrite_wheel(_wheel(producer), wheel, {"tensilelite/__main__.py": driver})
    _configure_staged_consumer(tmp_path, prefix, wheel)
    build = tmp_path / "build"
    _build(build, "sparse")
    expected = ["logic:1", "create-library:1"]
    assert runs.read_text().splitlines() == expected

    time.sleep(1.05)
    _run("cmake", "--install", str(native_build), "--prefix", str(prefix), "--component", "backend")
    # Restaging can replace the bytes without changing the name or timestamp.
    os.utime(backend, ns=(backend.stat().st_atime_ns, backend_timestamp))
    assert backend.read_bytes() != backend_bytes
    assert backend.stat().st_mtime_ns < (build / "sparse-TensileLogic.stamp").stat().st_mtime_ns
    assert extension.stat().st_mtime_ns == original_timestamp
    _build(build, "sparse")
    expected += ["logic:2", "create-library:2"]
    assert runs.read_text().splitlines() == expected
    _build(build, "sparse")
    assert runs.read_text().splitlines() == expected
    # A timestamp-only update must not regenerate kernels.
    backend.touch()
    _build(build, "sparse")
    assert runs.read_text().splitlines() == expected


@pytest.mark.parametrize("selection", ["wheel", "manifest"])
def test_selected_package_tracks_native_wheel_and_logic_changes(tmp_path, producer, selection):
    wheel = tmp_path / _wheel(producer).name
    runs = tmp_path / "runs"
    driver = (
        "import sys, os, tensilelite\nfrom pathlib import Path\n"
        f"assert Path(tensilelite.__file__).is_relative_to(Path({str(tmp_path / 'build')!r}))\n"
        "assert os.environ['ROCM_VERSION'] == '7.2.0'\n"
        f"with Path({str(runs)!r}).open('a') as output:\n"
        "    output.write(sys.argv[1] + '\\n')\n"
    )
    _rewrite_wheel(_wheel(producer), wheel, {"tensilelite/__main__.py": driver})
    manifest = tmp_path / "published.json"
    manifest.write_text(json.dumps({"wheel": wheel.name}))
    metadata = producer[1] / "metadata/metadata.json"
    logic = tmp_path / "logic"
    logic.mkdir()
    (logic / "one.yaml").write_text("initial")
    native = tmp_path / "native.cpp"
    native.write_text("int native() { return 1; }\n")
    wrapper = tmp_path / "rocisa/__init__.py"
    wrapper.parent.mkdir()
    wrapper.write_text("# native wrapper\n")
    argument = f'WHEEL "{wheel}"' if selection == "wheel" else f'WHEEL_MANIFEST "{manifest}"'
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.25)
project(generator_consumer LANGUAGES CXX)
add_library(_rocisa MODULE native.cpp)
set_target_properties(_rocisa PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/rocisa")
include("{_GENERATOR.as_posix()}")
block()
    tensilelite_prepare_generator(TARGET selected {argument} METADATA "{metadata}"
        PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}" ENVIRONMENT "ROCM_VERSION=7.2.0")
endblock()
create_device_library(TARGET generated GENERATOR selected LOGIC_PATH "{logic}"
    OUTPUT_DIR "${{CMAKE_BINARY_DIR}}/out" ARCHES gfx942)
""")
    build = tmp_path / "build"
    _configure(tmp_path, build, "-DCMAKE_CXX_COMPILER=c++")
    _build(build, "generated")
    expected = ["logic", "create-library"]
    assert runs.read_text().splitlines() == expected
    _build(build, "generated")
    assert runs.read_text().splitlines() == expected
    for change in ("native", "native-python", "wheel", "edit", "add", "remove"):
        time.sleep(1.05)
        if change == "native":
            native.write_text("int native() { return 2; }\n")
        elif change == "native-python":
            wrapper.write_text("# changed native wrapper\n")
        elif change == "wheel":
            _rewrite_wheel(wheel, wheel, {"tensilelite/new_resource.py": "CHANGED = True\n"})
            manifest.touch()  # local producer publishes the changed artifact
        elif change == "edit":
            (logic / "one.yaml").write_text("edited")
        elif change == "add":
            added = logic / "two.yaml"
            added.write_text("added")
            os.utime(added, (1, 1))
        else:
            (logic / "two.yaml").unlink()
        _build(build, "generated")
        expected += ["logic", "create-library"]
        assert runs.read_text().splitlines() == expected, change
        _build(build, "generated")
        assert runs.read_text().splitlines() == expected, change


@pytest.mark.parametrize(
    "case, producer_identity, therock_version, expected",
    [
        ("producer identity", "7.2.0", None, "identity=7.2.0"),
        ("matching version", "7.2.0", "7.2.0", "identity=7.2.0"),
        ("different version", "7.2.0", "7.3.0", "does not match the staged hipBLASLt"),
        ("development versus release", "7.2.0", "git", "does not match the staged hipBLASLt"),
        ("development build", None, "git", "identity=\n"),
        ("host sanitizer build", None, "ADHOCBUILD", "identity=\n"),
        ("different source", "7.2.0", None, "does not match the staged hipBLASLt"),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_staged_wheel_identity_must_match_the_producer(
    tmp_path, case, producer_identity, therock_version, expected, explicit
):
    command = [sys.executable, "-B", str(_SOURCE / "release_metadata.py"), "metadata"]
    if producer_identity:
        command += ["--rocm-identity", producer_identity]
    metadata = json.loads(_run(*command))
    if case == "different source":
        metadata["source_revision"] = "f" * 40
    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(json.dumps(metadata))
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.25)
project(identity NONE)
set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
include("{_STAGED_WHEEL.as_posix()}")
hipsparselt_select_staged_tensilelite_wheel(
    "{_SOURCE.as_posix()}" "{metadata_file.as_posix()}" selection identity)
message(STATUS "identity=${{identity}}")
message(STATUS "selection=${{selection}}")
""")
    args = [] if therock_version is None else [f"-DTHEROCK_PACKAGE_VERSION={therock_version}"]
    if explicit:
        args.append(f"-DTENSILELITE_GENERATOR_WHEEL={tmp_path / 'selected.whl'}")
        if case == "different source":
            # An explicit artifact is checked against the producer, not against
            # the consumer checkout. Wheel validation is exercised separately.
            expected = "identity=7.2.0"
    success = expected.startswith("identity=")
    output = _configure(tmp_path, tmp_path / "build", *args, success=success)
    assert expected in output, case
    if success:
        assert ("selection=WHEEL;" if explicit else "selection=WHEEL_MANIFEST;") in output


def test_test_artifact_installs_the_explicit_wheel(tmp_path, producer):
    wheel = tmp_path / _wheel(producer).name
    _rewrite_wheel(_wheel(producer), wheel, {"tensilelite/explicit_marker.py": "MARKER = 1\n"})
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.25)
project(test_artifact NONE)
set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
set(TENSILELITE_METADATA_FILE "{(producer[1] / 'metadata/metadata.json').as_posix()}")
set(TENSILELITE_GENERATOR_WHEEL "{wheel.as_posix()}")
include("{_HIPBLASLT.as_posix()}/cmake/TensileLiteWheel.cmake")
hipblaslt_install_tensilelite_test_wheel("{_SOURCE.as_posix()}" share/tests)
""")
    build = tmp_path / "build"
    _configure(tmp_path, build)
    prefix = tmp_path / "prefix"
    _run("cmake", "--install", str(build), "--prefix", str(prefix), "--component", "tests")
    assert (prefix / "share/tests/tensilelite/explicit_marker.py").is_file()
    assert [path.name for path in (prefix / "share/tests/wheels").iterdir()] == [wheel.name]
    assert not (build / "tensilelite-release-wheels").exists()


@pytest.mark.parametrize("failure", ["missing", "unreadable", "name", "version", "revision"])
def test_explicit_artifact_rejection(tmp_path, producer, failure):
    wheel = tmp_path / _wheel(producer).name
    replacements = {}
    metadata = json.loads((producer[1] / "metadata/metadata.json").read_text())
    if failure == "version":
        metadata["distribution_version"] = "0.0.0"
    elif failure == "revision":
        metadata["source_revision"] = "f" * 40
    elif failure == "name":
        with zipfile.ZipFile(_wheel(producer)) as archive:
            entry = next(
                name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
            )
            replacements[entry] = archive.read(entry).replace(b"Name: tensilelite", b"Name: other")
    if failure == "unreadable":
        wheel.write_bytes(b"not a wheel archive")
    elif failure != "missing":
        _rewrite_wheel(_wheel(producer), wheel, replacements)
    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(json.dumps(metadata))
    output = _run(
        sys.executable,
        str(_SOURCE / "scripts/prepare_generator.py"),
        "--wheel",
        str(wheel),
        "--metadata",
        str(metadata_file),
        "--check-only",
        success=False,
    )
    assert "Invalid TensileLite generator wheel" in output


def test_archive_without_revision_can_consume_a_stamped_wheel(tmp_path, producer):
    metadata = json.loads((producer[1] / "metadata/metadata.json").read_text())
    metadata["source_revision"] = "none"
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    _run(
        sys.executable,
        str(_SOURCE / "scripts/prepare_generator.py"),
        "--wheel",
        str(_wheel(producer)),
        "--metadata",
        str(path),
        "--check-only",
    )


@pytest.mark.parametrize("selected_native_exists", [True, False])
def test_selected_native_precedes_editable_install_finders(tmp_path, selected_native_exists):
    native = tmp_path / "native"
    native.mkdir()
    if selected_native_exists:
        (native / "rocisa.py").write_text("SELECTED = True\n")
    # Model an installed editable finder ahead of Python's ordinary PathFinder.
    # Falling through to it must never substitute another rocisa for our choice.
    script = f"""
import os, runpy, sys
class Editable:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rocisa":
            raise AssertionError("ambient editable rocisa was selected")
sys.meta_path.insert(0, Editable())
os.environ["TENSILELITE_GENERATOR_PYTHON_ROOT"] = {str(tmp_path)!r}
os.environ["TENSILELITE_GENERATOR_NATIVE_ROOT"] = {str(native)!r}
runpy.run_path({str(_SOURCE / "scripts/generator-bootstrap/sitecustomize.py")!r})
import rocisa
assert rocisa.SELECTED
"""
    output = _run(sys.executable, "-c", script, success=selected_native_exists)
    if not selected_native_exists:
        assert "Selected generator does not provide rocisa" in output
        assert "ambient editable rocisa was selected" not in output


def test_generator_launcher_beats_editable_finders_in_python_workers(tmp_path, producer):
    venv = tmp_path / "venv"
    _run(sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(venv))
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site_packages = Path(
        _run(str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))").strip()
    )
    (site_packages / "conflicting_editable.pth").write_text("import conflicting_editable\n")
    (site_packages / "conflicting_editable.py").write_text("""\
import sys
from types import SimpleNamespace

def find_spec(fullname, path=None, target=None):
    if fullname in ("tensilelite", "rocisa"):
        raise AssertionError(f"ambient editable finder selected for {fullname}")

sys.meta_path.insert(0, SimpleNamespace(find_spec=find_spec))
""")
    wheel = tmp_path / _wheel(producer).name
    _rewrite_wheel(_wheel(producer), wheel, {"tensilelite/selected.py": "SELECTED = True\n"})
    sdk = tmp_path / "selected hip"
    compiler = tmp_path / "selected compiler"
    suffix = ".exe" if os.name == "nt" else ""
    tools = [sdk / "bin" / f"selected-assembler{suffix}", compiler / f"selected-compiler{suffix}"]
    for tool in tools:
        tool.parent.mkdir(parents=True)
        tool.touch(mode=0o755)
    native = tmp_path / "native" / "rocisa" / "extension"
    host = tmp_path / "host runtime" / "host"
    for library in (native, host):
        library.parent.mkdir(parents=True)
        library.touch()
    (native.parent / "__init__.py").write_text("SELECTED = True\n")
    probe = tmp_path / "probe.py"
    probe.write_text(f"""\
import os, shutil, subprocess, sys
from pathlib import Path
import rocisa
from tensilelite.selected import SELECTED

assert SELECTED and rocisa.SELECTED
imports = "from tensilelite.selected import SELECTED; import rocisa; assert SELECTED and rocisa.SELECTED"
subprocess.run([sys.executable, "-c", imports], check=True)
for expected in {tuple(map(str, tools))!r}:
    assert Path(shutil.which(Path(expected).name)) == Path(expected)
runtime = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
assert Path({str(host.parent)!r}) in map(Path, os.environ[runtime].split(os.pathsep))
""")
    metadata = producer[1] / "metadata/metadata.json"
    (tmp_path / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.25)
project(generator_launcher NONE)
add_library(_rocisa SHARED IMPORTED)
set_property(TARGET _rocisa PROPERTY IMPORTED_LOCATION "{native.as_posix()}")
add_library(tensilelite-host SHARED IMPORTED)
set_property(TARGET tensilelite-host PROPERTY IMPORTED_LOCATION "{host.as_posix()}")
set(hip_DIR "{(sdk / "lib/cmake/hip").as_posix()}")
include("{_GENERATOR.as_posix()}")
tensilelite_prepare_generator(TARGET selected WHEEL "{wheel.as_posix()}"
    METADATA "{metadata.as_posix()}" PYTHON_EXECUTABLE "{python.as_posix()}"
    TOOL_BIN_DIRS "{compiler.as_posix()}")
tensilelite_generator_command(selected command dependencies)
add_custom_target(probe COMMAND ${{command}} "{probe.as_posix()}" DEPENDS ${{dependencies}} VERBATIM)
""")
    build = tmp_path / "build"
    _configure(tmp_path, build)
    _build(build, "probe")
