# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which libhipblaslt a fresh `import hipblaslt` really loads, read from /proc/self/maps (Linux).

Each case imports in a subprocess with a controlled environment, then checks the process has one
libhipblaslt and one HIP runtime, and that the libhipblaslt is the one the lookup chose.

Two extra cases run only when a second ROCm is available, because CI has one:
- HIPBLASLT_PY_TEST_ALT_LIBRARY: a libhipblaslt.so.1 from a different build, used as the override;
- HIPBLASLT_PY_TEST_OTHER_ROCM_LIB: another ROCm's lib directory, put on LD_LIBRARY_PATH.
"""

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest

import hipblaslt

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="reads /proc/self/maps"
)

_CHILD = textwrap.dedent(
    """
    import json, os, warnings
    warnings.simplefilter("ignore")
    import hipblaslt
    from hipblaslt import _loader
    maps = _loader.loaded_libraries()
    print(json.dumps({
        "path": hipblaslt.library.path,
        "source": hipblaslt.library.source,
        "hipblaslt": [os.path.realpath(p) for p in _loader.loaded_hipblaslt(maps, "linux")],
        "amdhip": sorted({os.path.realpath(p) for p in maps
                          if os.path.basename(p).startswith("libamdhip64.so")}),
    }))
    """
)

_DROP = (
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "ROCM_HOME",
    "HIPBLASLT_PY_LIBRARY",
    "LD_PRELOAD",
)


def _import_in_child(**env_overrides: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    env.update(env_overrides)
    out = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _import_in_child_without_rocm_sdk() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    code = "import sys; sys.modules['rocm_sdk'] = None\n" + _CHILD
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _assert_one_of_each(r: dict) -> None:
    assert r["hipblaslt"] == [os.path.realpath(r["path"])], r
    assert len(r["amdhip"]) == 1, f"two HIP runtimes in one process: {r['amdhip']}"


def _default_choice() -> dict:
    return _import_in_child()


def test_without_ld_library_path():
    r = _default_choice()
    _assert_one_of_each(r)
    assert r["source"] in {"rocm-sdk", "build"}, r


def test_with_only_ld_library_path():
    expected = _default_choice()
    r = _import_in_child(LD_LIBRARY_PATH=os.path.dirname(expected["path"]))
    _assert_one_of_each(r)
    assert r["hipblaslt"] == expected["hipblaslt"]


def test_build_time_fallback():
    # Without rocm_sdk or ROCM_PATH, the build-time library loads, with its HIP runtime first.
    r = _import_in_child_without_rocm_sdk()
    _assert_one_of_each(r)
    assert r["source"] == "build", r


def _copy_with_soname(real: str, dest_dir, swap_last: bytes) -> tuple[str, str, str]:
    """A copy of `real` under its SONAME's file name, with the SONAME's last character changed:
    (copy, real SONAME, new SONAME). The SONAME comes from the ELF, not the file name.
    """
    from hipblaslt import _loader

    soname = _loader.elf_dynamic(real).soname.encode()
    wrong = soname[:-1] + (swap_last if soname[-1:] != swap_last else b"9")
    data = open(real, "rb").read()
    assert data.count(soname + b"\0") == 1, soname
    copy = dest_dir / soname.decode()
    copy.write_bytes(data.replace(soname + b"\0", wrong + b"\0"))
    return str(copy), soname.decode(), wrong.decode()


def _loaded_dirs() -> str:
    """Every directory this process loads libraries from, so a copy in a temporary directory
    finds the dependencies its own RPATH would have."""
    from hipblaslt import _loader

    dirs = dict.fromkeys(os.path.dirname(p) for p in _loader.loaded_libraries())
    return os.pathsep.join(dirs)


def _run_child(code: str, **env_overrides: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    env.update(env_overrides)
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return out.stdout.strip()


def _hipblaslt_needing_another_runtime(dest_dir) -> tuple[str, str]:
    """A copy of hipBLASLt that needs a different HIP runtime SONAME than the installed one
    (say libamdhip64.so.6 when .so.7 is installed), with a copy of that runtime beside it:
    (the hipBLASLt copy, the runtime SONAME it needs)."""
    from hipblaslt import _loader

    runtime = _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    copy, installed, other = _copy_with_soname(runtime, dest_dir, b"6")
    os.rename(copy, dest_dir / other)
    data = open(hipblaslt.library.path, "rb").read()
    assert data.count(installed.encode() + b"\0") == 1
    fake = dest_dir / os.path.basename(hipblaslt.library.path)
    fake.write_bytes(data.replace(installed.encode() + b"\0", other.encode() + b"\0"))
    return str(fake), other


def test_an_override_needing_another_hip_runtime_than_core_is_refused(tmp_path):
    fake, other = _hipblaslt_needing_another_runtime(tmp_path)
    out = _run_child(
        f"""
        import os, warnings
        warnings.simplefilter("ignore")
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{other}" in str(e), e
        assert not any("libamdhip64" in l for l in open("/proc/self/maps"))
        del os.environ["HIPBLASLT_PY_LIBRARY"]
        import hipblaslt
        print("recovered")
        """,
        HIPBLASLT_PY_LIBRARY=fake,
        LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
    )
    assert out.endswith("recovered")


def test_a_preloaded_hipblaslt_on_another_runtime_maps_nothing_more(tmp_path):
    fake, other = _hipblaslt_needing_another_runtime(tmp_path)
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        maps = lambda: {{l.split()[-1] for l in open("/proc/self/maps") if "/" in l}}
        ctypes.CDLL("{fake}", mode=ctypes.RTLD_GLOBAL)
        before = maps()
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{other}" in str(e), e
        new = {{p for p in maps() - before if "libamdhip64" in p or "libhipblaslt" in p}}
        assert not new, new
        print("refused")
        """,
        LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
    )
    assert out.endswith("refused")


@contextlib.contextmanager
def _renamed_install(new_name: str):
    """A copy of hipBLASLt's library directory, as hard links on the same filesystem, with
    libhipblaslt's file renamed: companions, kernels and RPATH all resolve as they do for the
    real one. Skips the test where that can't be made (a read-only /opt/rocm, say)."""
    real = os.path.realpath(hipblaslt.library.path)
    lib_dir = os.path.dirname(real)
    try:
        copy = tempfile.mkdtemp(prefix="hipblaslt-test-", dir=os.path.dirname(lib_dir))
    except OSError as e:
        pytest.skip(f"can't make a directory next to {lib_dir}: {e}")
    try:
        for name in os.listdir(lib_dir):
            src = os.path.join(lib_dir, name)
            dst = os.path.join(copy, new_name if src == real else name)
            if os.path.isdir(src):
                os.symlink(src, dst)
            else:
                try:
                    os.link(os.path.realpath(src), dst)
                except OSError as e:
                    pytest.skip(f"can't hard-link {src} next to it: {e}")
        yield os.path.join(copy, new_name)
    finally:
        shutil.rmtree(copy, ignore_errors=True)


def test_a_preloaded_hipblaslt_is_known_by_its_soname_not_its_file_name():
    # other-blas.so is libhipblaslt.so.N inside, and _core binds to it, so it's the hipBLASLt
    # the bindings use and report, the only one in the process.
    with _renamed_install("other-blas.so") as fake:
        out = _run_child(
            f"""
            import ctypes, warnings
            warnings.simplefilter("ignore")
            ctypes.CDLL("{fake}", mode=ctypes.RTLD_GLOBAL)
            import hipblaslt
            assert hipblaslt.library.path == "{fake}", hipblaslt.library
            assert hipblaslt.library.source == "already loaded", hipblaslt.library
            print("bound")
            """
        )
    assert out.endswith("bound")


def test_a_renamed_hip_runtime_is_still_a_hip_runtime(tmp_path):
    # renamed-hip.so is another HIP runtime inside, so the import refuses before loading.
    from hipblaslt import _loader

    runtime = _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    copy, _, other = _copy_with_soname(runtime, tmp_path, b"6")
    renamed = tmp_path / "renamed-hip.so"
    os.rename(copy, renamed)
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        ctypes.CDLL("{renamed}", mode=ctypes.RTLD_GLOBAL)
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{renamed}" in str(e), e
        assert not any("libhipblaslt" in l for l in open("/proc/self/maps"))
        print("refused")
        """,
        LD_LIBRARY_PATH=_loaded_dirs(),
    )
    assert out.endswith("refused")


def test_an_override_with_the_wrong_soname_is_refused_before_loading(tmp_path):
    # Its file name says libhipblaslt.so.N; its SONAME doesn't. Refused before it's mapped, so
    # the process can recover.
    fake, _, wrong = _copy_with_soname(hipblaslt.library.path, tmp_path, b"0")
    out = _run_child(
        f"""
        import os, warnings
        warnings.simplefilter("ignore")
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{wrong}" in str(e), e
        assert not any("{fake}" in l for l in open("/proc/self/maps"))
        del os.environ["HIPBLASLT_PY_LIBRARY"]
        import hipblaslt
        print("recovered")
        """,
        HIPBLASLT_PY_LIBRARY=fake,
    )
    assert out.endswith("recovered")


def test_an_already_loaded_copy_is_judged_by_its_soname(tmp_path):
    # Something else loaded a libhipblaslt.so.N whose SONAME is another one. _core would load a
    # second hipBLASLt beside it, so the import raises before importing _core.
    real = hipblaslt.library.path
    fake, needed, wrong = _copy_with_soname(real, tmp_path, b"0")
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        ctypes.CDLL("{fake}", mode=ctypes.RTLD_GLOBAL)
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "need {needed}" in str(e), e
        mapped = {{l.split()[-1] for l in open("/proc/self/maps") if "libhipblaslt" in l}}
        assert mapped == {{"{fake}"}}, mapped
        print("refused")
        """,
        LD_LIBRARY_PATH=_loaded_dirs(),
    )
    assert out.endswith("refused")


def test_another_hip_runtime_is_refused_before_hipblaslt_loads(tmp_path):
    from hipblaslt import _loader

    runtime = _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    fake, needed, wrong = _copy_with_soname(runtime, tmp_path, b"5")
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        ctypes.CDLL("{fake}", mode=ctypes.RTLD_GLOBAL)
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{needed}" in str(e), e
        assert not any("libhipblaslt" in l for l in open("/proc/self/maps"))
        print("refused")
        """,
        LD_LIBRARY_PATH=_loaded_dirs(),
    )
    assert out.endswith("refused")


def test_override_wins():
    expected = _default_choice()
    r = _import_in_child(HIPBLASLT_PY_LIBRARY=expected["path"])
    _assert_one_of_each(r)
    assert r["source"] == "HIPBLASLT_PY_LIBRARY"
    assert r["hipblaslt"] == expected["hipblaslt"]


@pytest.mark.skipif(
    not os.environ.get("HIPBLASLT_PY_TEST_ALT_LIBRARY"),
    reason="needs a second hipBLASLt build",
)
def test_override_to_another_build():
    alt = os.environ["HIPBLASLT_PY_TEST_ALT_LIBRARY"]
    r = _import_in_child(HIPBLASLT_PY_LIBRARY=alt)
    _assert_one_of_each(r)
    assert r["hipblaslt"] == [os.path.realpath(alt)]


@pytest.mark.skipif(
    not os.environ.get("HIPBLASLT_PY_TEST_OTHER_ROCM_LIB"),
    reason="needs a second ROCm install",
)
def test_another_rocm_on_ld_library_path_doesnt_leak_in():
    expected = _default_choice()
    r = _import_in_child(LD_LIBRARY_PATH=os.environ["HIPBLASLT_PY_TEST_OTHER_ROCM_LIB"])
    _assert_one_of_each(r)
    assert r["hipblaslt"] == expected["hipblaslt"]


def test_this_process_matches_the_lookup():
    # The test session itself was imported the same way.
    found = [
        os.path.realpath(p)
        for p in hipblaslt._loader.loaded_hipblaslt(
            hipblaslt._loader.loaded_libraries(), "linux"
        )
    ]
    assert found == [os.path.realpath(hipblaslt.library.path)]
