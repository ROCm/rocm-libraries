"""Exercise the real CMake wheel lifecycle and consumer environment with real pip.

Only the wheels and pack payload are synthetic: CMake owns provisioning, digest
invalidation, ordering, and launching the consumer. All installs belong to
isolated temporary environments, never the pytest interpreter or its user site.
"""

import base64
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import pytest
from cmake_harness import SuppliedPython, consumer_preamble, write_module

pytestmark = pytest.mark.quick

# Executed both outside packaging (parent inventory) and by the pack consumer.
PROBE = """
import importlib
import importlib.metadata
import importlib.util
import json
import os
import site
import sys
from pathlib import Path

names = ('rocke', 'kernels', 'msgpack', 'zstandard', 'ambient', 'second_only',
         'script_choice', 'removed_module')
modules = {}
for name in names:
    spec = importlib.util.find_spec(name)
    if spec is not None:
        module = importlib.import_module(name)
        modules[name] = {'origin': str(Path(module.__file__).resolve()),
                         'value': getattr(module, 'VALUE', None)}
result = {
    'modules': modules,
    'inventory': sorted((d.metadata['Name'], d.version, str(d.locate_file('')))
                        for d in importlib.metadata.distributions()),
    'python': sys.executable,
    'path': sys.path,
    'user_site_enabled': site.ENABLE_USER_SITE,
    'env': {key: os.environ.get(key) for key in
            ('ROCKE_BACKEND', 'ROCKE_CPP_STRICT', 'ROCKE_COMGR_LIB', 'ROCKE_LLVM_FLAVOR',
             'HKP_PACK_JOBS', 'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE')},
}
"""

CONSUMER = (
    PROBE
    + """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--out-root', type=Path)
parser.add_argument('--kpack-python-dir')
parser.add_argument('--rocke-wheel-stamp', type=Path)
args, _ = parser.parse_known_args()
# A successful consumer requires all four imports, not just find_spec results.
import rocke, kernels, msgpack, zstandard
result['kpack'] = args.kpack_python_dir
result['digest'] = args.rocke_wheel_stamp.read_text().strip()
args.out_root.mkdir(parents=True, exist_ok=True)
(args.out_root / 'imports.json').write_text(json.dumps(result), encoding='utf-8')
"""
)


def _wheel(directory, distribution, files):
    """Write a valid, deterministic pure-Python wheel, including RECORD hashes."""
    directory.mkdir(parents=True, exist_ok=True)
    info = f"{distribution}-0.1.0.dist-info"
    contents = {name: text.encode() for name, text in files.items()}
    contents[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 0.1.0\n"
        # Dropping --no-deps must fail rather than accidentally finding a host dep.
        "Requires-Dist: hkp-unavailable-fixture-dependency\n\n"
    ).encode()
    contents[f"{info}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: hkp-test\nRoot-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode()
    records = []
    for name, data in contents.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        records.append(f"{name},sha256={digest.decode()},{len(data)}\n")
    records.append(f"{info}/RECORD,,\n")
    contents[f"{info}/RECORD"] = "".join(records).encode()
    path = directory / f"{distribution}-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for name, data in contents.items():
            wheel.writestr(zipfile.ZipInfo(name), data)
    return path


class _Environment(SuppliedPython):
    def __init__(self, root, *, cmake, make_program, pip=True, user_site=False):
        self.cmake = cmake
        self.make_program = make_program
        self.source = root / "source with spaces"
        self.build_dir = root / "build with spaces"
        self.wheels = root / "local wheels"
        self.source.mkdir(parents=True)
        super().__init__(root, pip=pip, user_site=user_site)
        self.private = self.build_dir / "hkp-rocke-python"
        self.ready = self.private / ".installed"
        self.digest = self.build_dir / "hkp-rocke-wheels.sha256"
        self.write_wheels()
        (self.source / "consumer.py").write_text(CONSUMER, encoding="utf-8")
        (self.source / "authored").mkdir()
        self.loose = self.source / "loose" / "model.bin"
        self.loose.parent.mkdir()
        self.loose.write_text("model-one", encoding="utf-8")
        (self.source / "kpack with spaces" / "rocm_kpack").mkdir(parents=True)
        (self.source / "CMakeLists.txt").write_text(
            consumer_preamble("HkpPythonEnvironment")
            + """set(ROCKE_WHEEL_VERSION 0.1.0)
hkp_rocke_wheel_stamp(wheel_stamp)
hkp_rocke_wheel_python_interp(interp ready python_dir "${wheel_stamp}")
set(HKP_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/consumer.py")
foreach(label first second)
    hkp_wire_pack_target(
        NAME "${label}"
        SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/authored"
        OUT_ROOT "${CMAKE_CURRENT_BINARY_DIR}/${label}"
        ARCHES gfx942 HIP_COMPILER unused
        ROCM_KPACK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kpack with spaces"
        ENABLE_ROCKE ON ROCKE_INTERP "${interp}" ROCKE_READY "${ready}"
        ROCKE_PYTHON_DIR "${python_dir}" ROCKE_WHEEL_STAMP "${wheel_stamp}"
        ROCKE_COMGR_LIB "${HIPKERNELPROVIDER_ROCKE_COMGR_LIB}"
        ROCKE_LLVM_FLAVOR "${HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR}" PACK_JOBS 2
        STAGE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/loose/model.bin" "gfx942/model.bin")
endforeach()
""",
            encoding="utf-8",
        )

    def write_wheels(self, value="wheel-one", *, removed=True, invalid=False):
        files = {"rocke/__init__.py": f"VALUE = {value!r}\n"}
        if invalid:
            files["rocke/__init__.py"] = "raise ImportError('invalid fixture wheel')\n"
        if removed:
            files["removed_module.py"] = "VALUE = 'old-only'\n"
        self.platform_wheel = _wheel(self.wheels, "rocke", files)
        self.library_wheel = _wheel(
            self.wheels,
            "rocke_library",
            {"kernels/__init__.py": f"VALUE = {value!r}\n"},
        )

    def configure(self, *, python=None, comgr_lib=None, llvm_flavor="", success=True):
        # CMAKE_MAKE_PROGRAM is supplied rather than discovered so the Ninja the
        # surrounding build uses drives this sub-build too.
        return self.run(
            self.cmake,
            "-S",
            self.source,
            "-B",
            self.build_dir,
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={self.make_program}",
            f"-DPython3_EXECUTABLE={python or self.python}",
            f"-DROCKE_WHEEL_DIR={self.wheels}",
            f"-DHIPKERNELPROVIDER_ROCKE_COMGR_LIB="
            f"{comgr_lib if comgr_lib is not None else self.root / 'comgr with spaces'}",
            f"-DHIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR={llvm_flavor}",
            success=success,
        )

    def build(self, *, success=True):
        # Both consumers share the actual provisioning producer. Let Ninja select
        # its normal parallelism instead of serializing this regression.
        return self.run(
            self.cmake,
            "--build",
            self.build_dir,
            "--target",
            "hkp_packaging_first",
            "hkp_packaging_second",
            success=success,
        )

    def snapshot(self):
        return json.loads(
            self.run(self.python, "-c", PROBE + "\nprint(json.dumps(result))").stdout
        )

    def consumer(self, name="first"):
        return json.loads(
            (self.build_dir / name / "imports.json").read_text(encoding="utf-8")
        )

    def advance_file_clock(self, *outputs):
        # Observe a later filesystem tick instead of guessing a sleep duration or
        # aging readiness behind unrelated inputs (which would force a rebuild).
        newest = max(
            path.stat().st_mtime_ns for path in (self.ready, self.digest, *outputs)
        )
        clock = self.root / "filesystem-clock"
        deadline = time.monotonic() + 10
        while True:
            clock.touch()
            if clock.stat().st_mtime_ns > newest:
                return
            assert time.monotonic() < deadline, "filesystem clock did not advance"
            time.sleep(0.01)


def _assert_wheels(environment, value):
    assert environment.ready.is_file()
    for label in ("first", "second"):
        result = environment.consumer(label)
        for name in ("rocke", "kernels"):
            module = result["modules"][name]
            assert module["value"] == value
            assert Path(module["origin"]).is_relative_to(environment.private)
        assert Path(result["python"]) == environment.python
        assert result["digest"] == environment.digest.read_text().strip()


@pytest.fixture
def build_environment(tmp_path, cmake, cmake_make_program):
    """Build an _Environment wired to the CMake and build tool of this build."""

    def factory(**kwargs):
        return _Environment(
            tmp_path, cmake=cmake, make_program=cmake_make_program, **kwargs
        )

    return factory


def test_pth_runtime_and_parent_inventory_preserved(tmp_path, build_environment):
    env = build_environment()
    parent_wheels = tmp_path / "parent wheels"
    parent_rocke = _wheel(
        parent_wheels, "rocke", {"rocke/__init__.py": "VALUE = 'parent'\n"}
    )
    parent_kernels = _wheel(
        parent_wheels, "rocke_library", {"kernels/__init__.py": "VALUE = 'parent'\n"}
    )
    env.run(
        env.python,
        "-m",
        "pip",
        "--disable-pip-version-check",
        "install",
        "--no-index",
        "--no-deps",
        parent_rocke,
        parent_kernels,
    )
    before = env.snapshot()
    assert before["modules"]["rocke"]["value"] == "parent"
    for name in ("msgpack", "zstandard"):
        assert Path(before["modules"][name]["origin"]).parent == env.runtime
    env.configure()
    env.build()
    _assert_wheels(env, "wheel-one")
    for name in ("msgpack", "zstandard"):
        assert env.consumer()["modules"][name] == before["modules"][name]
    assert env.snapshot() == before


def test_enabled_user_site_runtime_preserved(tmp_path, build_environment):
    env = build_environment(user_site=True)
    (env.site / "hkp_fixture_runtime.pth").unlink()
    user_site = Path(
        env.run(
            env.python, "-c", "import site; print(site.getusersitepackages())"
        ).stdout.strip()
    )
    assert user_site.is_relative_to(tmp_path)
    for name in ("msgpack", "zstandard"):
        write_module(user_site, name, "user-site")
    before = env.snapshot()
    assert before["user_site_enabled"] is True
    for name in ("msgpack", "zstandard"):
        assert Path(before["modules"][name]["origin"]).parent == user_site
    env.configure()
    env.build()
    _assert_wheels(env, "wheel-one")
    for name in ("msgpack", "zstandard"):
        assert env.consumer()["modules"][name] == before["modules"][name]
    assert env.snapshot() == before


def test_execution_time_pythonpath_and_startup_precedence(tmp_path, build_environment):
    env = build_environment()
    first, second = tmp_path / "ambient first", tmp_path / "ambient second"
    write_module(first, "ambient", "first")
    write_module(second, "ambient", "second")
    write_module(second, "second_only", "preserved")
    write_module(first, "rocke", "ambient-conflict")
    write_module(first, "kernels", "ambient-conflict")
    write_module(first, "script_choice", "ambient")
    write_module(env.source, "script_choice", "script-directory")
    env.configure()
    # Change after configure: the production command must preserve execution-time
    # PYTHONPATH, not reconstruct a configure-time snapshot of the environment.
    env.env["PYTHONPATH"] = os.pathsep.join(map(str, (first, second)))
    env.build()
    _assert_wheels(env, "wheel-one")
    result = env.consumer()
    assert result["modules"]["ambient"]["value"] == "first"
    assert result["modules"]["second_only"]["value"] == "preserved"
    assert result["modules"]["script_choice"]["value"] == "script-directory"
    assert list(map(Path, result["env"]["PYTHONPATH"].split(os.pathsep))) == [
        env.private,
        first,
        second,
    ]
    assert result["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert result["env"]["ROCKE_BACKEND"] == "python"
    assert result["env"]["ROCKE_CPP_STRICT"] == "1"
    assert result["env"]["HKP_PACK_JOBS"] == "2"
    assert Path(result["env"]["ROCKE_COMGR_LIB"]) == tmp_path / "comgr with spaces"
    # Not passed by this test's configure(): absent downstream too, not an empty string
    # silently swallowed somewhere in the forwarding.
    assert not result["env"]["ROCKE_LLVM_FLAVOR"]
    assert Path(result["kpack"]) == env.source / "kpack with spaces"


def test_rocke_llvm_flavor_pin_arrives_and_changes_the_input_manifest(
    tmp_path, build_environment
):
    """HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR reaches the pack step's environment as
    ROCKE_LLVM_FLAVOR, same as ROCKE_COMGR_LIB; changing either -- independently --
    changes the recorded input manifest (hkp-<name>-inputs.txt), so a repack is not
    silently skipped when only the LLVM flavor moves."""
    env = build_environment()
    env.configure(llvm_flavor="llvm22")
    env.build()
    result = env.consumer()
    assert result["env"]["ROCKE_LLVM_FLAVOR"] == "llvm22"

    manifest_path = env.build_dir / "hkp-first-inputs.txt"
    base_manifest = manifest_path.read_text(encoding="utf-8")
    assert "llvm22" in base_manifest

    # Only the flavor changes.
    env.configure(llvm_flavor="llvm24")
    flavor_changed = manifest_path.read_text(encoding="utf-8")
    assert flavor_changed != base_manifest
    assert "llvm24" in flavor_changed

    # Back to the base flavor, only the COMGR path changes.
    env.configure(llvm_flavor="llvm22", comgr_lib=tmp_path / "comgr-two")
    comgr_changed = manifest_path.read_text(encoding="utf-8")
    assert comgr_changed != base_manifest
    assert "comgr-two" in comgr_changed


@pytest.mark.parametrize("missing", ["interpreter", "pip", "msgpack", "zstandard"])
def test_missing_supplied_prerequisite_fails_early(
    tmp_path, missing, build_environment
):
    env = build_environment(pip=missing != "pip")
    python = env.python
    if missing == "interpreter":
        python = tmp_path / "absent interpreter"
    elif missing in ("msgpack", "zstandard"):
        (env.runtime / f"{missing}.py").unlink()
    proc = env.configure(python=python, success=False)
    diagnostic = " ".join((proc.stdout + proc.stderr).split())
    assert missing in diagnostic
    assert str(python) in diagnostic
    # Assert actionable prerequisites, not full diagnostic prose.
    assert "Python3_EXECUTABLE" in diagnostic or "install" in diagnostic
    assert not env.ready.exists()
    assert not (env.build_dir / "first" / "imports.json").exists()


def test_same_version_refresh_removes_old_modules(build_environment):
    env = build_environment()
    env.configure()
    env.build()
    assert env.consumer()["modules"]["removed_module"]["value"] == "old-only"
    old_digest = env.digest.read_text()
    env.advance_file_clock()
    before = env.ready.stat().st_mtime_ns
    env.write_wheels("wheel-two", removed=False)
    env.build()
    _assert_wheels(env, "wheel-two")
    assert "removed_module" not in env.consumer()["modules"]
    assert env.digest.read_text() != old_digest
    assert env.ready.stat().st_mtime_ns != before


def test_identical_wheels_do_not_reinstall(build_environment):
    env = build_environment()
    env.configure()
    env.build()
    marker = env.private / "installation-must-survive"
    marker.write_text("untouched", encoding="utf-8")
    watched = (env.digest, env.ready, env.private / "rocke" / "__init__.py")
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in watched]
    env.advance_file_clock()
    for wheel in (env.platform_wheel, env.library_wheel):
        wheel.write_bytes(wheel.read_bytes())
    env.build()
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in watched] == before
    assert marker.read_text() == "untouched"
    _assert_wheels(env, "wheel-one")


def test_deleted_private_directory_recovers(build_environment):
    env = build_environment()
    env.configure()
    env.build()
    sibling = env.build_dir / "unrelated-build-output"
    sibling.write_text("keep", encoding="utf-8")
    shutil.rmtree(env.private)
    assert not env.ready.exists()
    env.build()
    _assert_wheels(env, "wheel-one")
    assert sibling.read_text() == "keep"


@pytest.mark.parametrize("failure", ["corrupt-wheel", "invalid-import"])
def test_failed_refresh_clears_readiness_and_recovers(failure, build_environment):
    env = build_environment()
    env.configure()
    env.build()
    outputs = [env.build_dir / label / "imports.json" for label in ("first", "second")]
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in outputs]
    env.advance_file_clock()
    if failure == "corrupt-wheel":
        env.platform_wheel.write_bytes(b"not a wheel archive")
    else:
        env.write_wheels("broken", invalid=True)
    env.build(success=False)
    assert not env.ready.exists()
    # Neither consumer may run after failed provisioning.
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in outputs] == before
    env.write_wheels("repaired", removed=False)
    env.build()
    _assert_wheels(env, "repaired")
    assert "removed_module" not in env.consumer()["modules"]


def test_staged_files_survive_a_repack_and_follow_their_source(build_environment):
    """A pack wipes OUT_ROOT; files staged into it must come back with every pack."""
    env = build_environment()
    authored = env.source / "authored" / "descriptor.json"
    authored.write_text("one", encoding="utf-8")
    env.configure()
    env.build()
    packed = env.build_dir / "first" / "imports.json"
    staged = env.build_dir / "first" / "gfx942" / "model.bin"
    # The pack edge's output: the build compares an input's mtime against this, and it is
    # written last, so the clock must pass it before an edit can count as newer.
    stamp = env.build_dir / "first" / ".hkp-packed.stamp"
    assert staged.read_text(encoding="utf-8") == "model-one"

    # An edit to the authored root alone repacks, and the repack wipes the tree.
    before = packed.stat().st_mtime_ns
    env.advance_file_clock(packed, staged, stamp)
    authored.write_text("two", encoding="utf-8")
    env.build()
    assert packed.stat().st_mtime_ns != before
    assert staged.read_text(encoding="utf-8") == "model-one"

    # An edit to the staged source alone reaches the tree.
    env.advance_file_clock(packed, staged, stamp)
    env.loose.write_text("model-two", encoding="utf-8")
    env.build()
    assert staged.read_text(encoding="utf-8") == "model-two"
