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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import hipblaslt
    from hipblaslt import _loader
    maps = _loader.loaded_libraries()
    # Classified by SONAME, as the loader does, so a renamed second copy still counts.
    soname = _loader._soname_of
    print(json.dumps({
        "path": hipblaslt.library.path,
        "source": hipblaslt.library.source,
        "hip_runtime": hipblaslt.library.hip_runtime,
        "hipblaslt": [os.path.realpath(p) for p in _loader.loaded_hipblaslt(maps, "linux", soname)],
        "amdhip": sorted({os.path.realpath(p) for p in _loader.loaded_hip_runtimes(maps, "linux", soname)}),
        "warnings": [str(w.message) for w in caught
                     if issubclass(w.category, _loader.HipblasLtLoadWarning)],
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
            assert "{other}" in str(e) and "built against" in str(e), e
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
            assert "{other}" in str(e) and "importing hipblaslt needs" in str(e), e
        new = {{p for p in maps() - before if "libamdhip64" in p or "libhipblaslt" in p}}
        assert not new, new
        print("refused")
        """,
        LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
    )
    assert out.endswith("refused")


@contextlib.contextmanager
def _mirror(copies=(), edits=None, rename=None, lib_dir=None):
    """A copy of hipBLASLt's library directory next to it, on the same filesystem, so
    companions, kernels and $ORIGIN RPATHs resolve as they do for the real one. Files are hard
    links, except `copies` (real copies: the same bytes, another file), `edits` ({name:
    function(bytes) -> bytes}, applied to copies) and `rename` ({name: new name}). Yields the
    directory. Skips the test where that can't be made (a read-only /opt/rocm, say). `lib_dir`
    mirrors another directory than hipBLASLt's."""
    edits, rename = dict(edits or {}), dict(rename or {})
    lib_dir = lib_dir or os.path.dirname(os.path.realpath(hipblaslt.library.path))
    try:
        mirror = tempfile.mkdtemp(
            prefix="hipblaslt-test-", dir=os.path.dirname(lib_dir)
        )
    except OSError as e:
        pytest.skip(f"can't make a directory next to {lib_dir}: {e}")
    try:
        for name in os.listdir(lib_dir):
            src = os.path.join(lib_dir, name)
            dst = os.path.join(mirror, rename.get(name, name))
            if not os.path.exists(src):
                continue
            if os.path.isdir(src):
                os.symlink(src, dst)
            elif name in copies or name in edits:
                data = open(os.path.realpath(src), "rb").read()
                open(dst, "wb").write(edits.get(name, lambda b: b)(data))
            else:
                try:
                    os.link(os.path.realpath(src), dst)
                except OSError as e:
                    pytest.skip(f"can't hard-link {src} next to it: {e}")
        yield mirror
    finally:
        shutil.rmtree(mirror, ignore_errors=True)


def _runpath(data: bytes) -> bytes:
    """`data`, an ELF, with DT_RPATH retagged DT_RUNPATH: the search order /opt/rocm's
    libraries and invoke build's use, where LD_LIBRARY_PATH comes first."""
    import struct

    b = bytearray(data)
    (phoff,) = struct.unpack_from("<Q", b, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", b, 0x36)
    for i in range(phnum):
        p_type, _, off, _, _, size = struct.unpack_from(
            "<IIQQQQ", b, phoff + i * phentsize
        )
        if p_type == 2:
            for o in range(off, off + size, 16):
                (tag,) = struct.unpack_from("<q", b, o)
                if tag == 15:
                    struct.pack_into("<q", b, o, 29)
                    return bytes(b)
                if tag == 0:
                    break
    pytest.skip("this libhipblaslt has no DT_RPATH to retag")


def _lib_name() -> str:
    return os.path.basename(os.path.realpath(hipblaslt.library.path))


def _origami_name() -> str:
    """The file name hipBLASLt's origami dependency goes by: liborigami's SONAME, whatever its
    version is in this build (liborigami.so.2 or liborigami.so.2.0, say), so the tests don't
    name a version that the next ABI bump would invalidate."""
    from hipblaslt import _loader

    lib_dir = os.path.dirname(os.path.realpath(hipblaslt.library.path))
    names = sorted(
        (n for n in os.listdir(lib_dir) if n.startswith("liborigami.so.")), key=len
    )
    if not names:
        pytest.skip(f"no liborigami.so.* next to hipBLASLt in {lib_dir}")
    # Prefer the entry that is its own SONAME; else the shortest versioned name.
    for name in names:
        if _loader._soname_of(os.path.join(lib_dir, name)) == name:
            return name
    return names[0]


def test_a_preloaded_hipblaslt_is_known_by_its_soname_not_its_file_name():
    # other-blas.so is libhipblaslt.so.N inside, and _core binds to it, so it's the hipBLASLt
    # the bindings use and report, the only one in the process.
    with _mirror(rename={_lib_name(): "other-blas.so"}) as mirror:
        fake = os.path.join(mirror, "other-blas.so")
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


# --- one test for each protection: removing it fails here ----------------------------------------


def _child_json(code: str, **env) -> dict:
    return json.loads(_run_child(code, **env).splitlines()[-1])


def test_a_companion_from_another_build_is_refused_before_hipblaslt_loads(tmp_path):
    # A copy, not a hard link: the same bytes, but another build as far as the files go.
    other = tmp_path / _origami_name()
    other.write_bytes(
        open(
            os.path.join(
                os.path.dirname(os.path.realpath(hipblaslt.library.path)),
                _origami_name(),
            ),
            "rb",
        ).read()
    )
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        ctypes.CDLL("{other}", mode=ctypes.RTLD_GLOBAL)
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "different builds" in str(e) and "{other}" in str(e), e
        assert not any("libhipblaslt" in l for l in open("/proc/self/maps"))
        print("refused")
        """,
        LD_LIBRARY_PATH=_loaded_dirs(),
    )
    assert out.endswith("refused")


def test_a_hard_linked_companion_elsewhere_is_the_same_build():
    with _mirror() as mirror:
        r = _child_json(
            f"import ctypes; ctypes.CDLL({os.path.join(mirror, _origami_name())!r}, mode=ctypes.RTLD_GLOBAL)\n"
            + _CHILD
        )
    _assert_one_of_each(r)


def test_an_already_loaded_copy_that_isnt_the_build_warns():
    with _mirror(copies=[_lib_name()]) as mirror:
        fake = os.path.join(mirror, _lib_name())
        r = _child_json(
            f"import ctypes; ctypes.CDLL({fake!r}, mode=ctypes.RTLD_GLOBAL)\n" + _CHILD
        )
    assert r["path"] == fake and r["source"] == "already loaded", r
    assert any("already loaded" in w and fake in w for w in r["warnings"]), r[
        "warnings"
    ]


def test_the_override_warning_names_the_runtime_that_loaded():
    with _mirror() as mirror:
        fake = os.path.join(mirror, _lib_name())
        r = _child_json(_CHILD, HIPBLASLT_PY_LIBRARY=fake)
    _assert_one_of_each(r)
    assert any(
        "HIPBLASLT_PY_LIBRARY" in w and os.path.basename(r["hip_runtime"]) in w
        for w in r["warnings"]
    ), r["warnings"]


def test_a_build_time_library_runs_on_its_recorded_runtime():
    from hipblaslt import _build_info

    r = _import_in_child_without_rocm_sdk()
    assert r["source"] == "build", r
    # The path as loaded tells the preload apart from the library's own RPATH lookup, when the
    # recorded runtime lives elsewhere (the rocm-sdk wheels' devel copy, say).
    assert os.path.samefile(r["hip_runtime"], _build_info.HIP_RUNTIME), r


def test_ld_library_path_cant_supply_companions_to_a_runpath_library(tmp_path):
    # /opt/rocm's libraries use DT_RUNPATH, so LD_LIBRARY_PATH is searched first: another
    # build's companion there must not be used.
    lib_dir = os.path.dirname(os.path.realpath(hipblaslt.library.path))
    other = tmp_path / "libtensilelite-host.so.1"
    other.write_bytes(
        open(os.path.join(lib_dir, "libtensilelite-host.so.1"), "rb").read()
    )
    with _mirror(edits={_lib_name(): _runpath}) as mirror:
        fake = os.path.join(mirror, _lib_name())
        r = _child_json(
            _CHILD,
            HIPBLASLT_PY_LIBRARY=fake,
            LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
        )
    assert r["path"] == fake, r
    _assert_one_of_each(r)


def test_a_relative_override_loads_the_file_it_names():
    with _mirror() as mirror:
        out = subprocess.run(
            [sys.executable, "-c", _CHILD],
            env={
                **{k: v for k, v in os.environ.items() if k not in _DROP},
                "HIPBLASLT_PY_LIBRARY": os.path.join(
                    os.path.basename(mirror), _lib_name()
                ),
            },
            cwd=os.path.dirname(mirror),
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert out.returncode == 0, out.stderr[-4000:]
        r = json.loads(out.stdout.strip().splitlines()[-1])
        assert r["path"] == os.path.join(mirror, _lib_name()), r


def test_an_override_that_cant_take_effect_is_refused_before_loading():
    # Something else already has another hipBLASLt: the override is refused outright, before it's
    # mapped, rather than caught by the linker check afterward.
    with _mirror(copies=[_lib_name()]) as mirror:
        loaded = os.path.join(mirror, _lib_name())
        out = _run_child(
            f"""
            import ctypes, warnings
            warnings.simplefilter("ignore")
            ctypes.CDLL({loaded!r}, mode=ctypes.RTLD_GLOBAL)
            try:
                import hipblaslt
                raise SystemExit("imported")
            except ImportError as e:
                assert "can't take effect" in str(e), e
            mapped = {{l.split()[-1] for l in open("/proc/self/maps") if "libhipblaslt" in l}}
            assert mapped == {{{loaded!r}}}, mapped
            print("refused")
            """,
            HIPBLASLT_PY_LIBRARY=os.path.realpath(hipblaslt.library.path),
        )
    assert out.endswith("refused")


def test_a_wheel_copy_that_isnt_the_build_warns():
    # The rocm-sdk wheels supply a copy that isn't the build-time library (another file).
    with _mirror(copies=[_lib_name()]) as mirror:
        fake = os.path.join(mirror, _lib_name())
        sdk = textwrap.dedent(
            f"""
            import sys, types
            sdk = types.ModuleType("rocm_sdk")
            sdk.find_libraries = lambda name: [{fake!r}] if name == "hipblaslt" else []
            sys.modules["rocm_sdk"] = sdk
            """
        )
        r = _child_json(sdk + _CHILD)
    assert r["path"] == fake and r["source"] == "rocm-sdk", r
    assert any("rocm-sdk wheels" in w and fake in w for w in r["warnings"]), r[
        "warnings"
    ]


def test_a_build_time_library_on_another_runtime_warns(tmp_path):
    from hipblaslt import _build_info, _loader

    runtime = _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    copy = tmp_path / _loader.elf_dynamic(runtime).soname
    copy.write_bytes(open(runtime, "rb").read())
    code = (
        "import sys, ctypes; sys.modules['rocm_sdk'] = None\n"
        f"ctypes.CDLL({str(copy)!r}, mode=ctypes.RTLD_GLOBAL)\n" + _CHILD
    )
    r = _child_json(code, LD_LIBRARY_PATH=_loaded_dirs())
    assert r["source"] == "build" and r["hip_runtime"] == str(copy), r
    assert any(
        str(copy) in w and _build_info.HIP_RUNTIME in w for w in r["warnings"]
    ), r["warnings"]


def _package_copy(tmp_path, **build_info) -> str:
    """A copy of the installed hipblaslt package with some _build_info.py values replaced, for a
    child to import first through PYTHONPATH. Returns the PYTHONPATH entry."""
    src = os.path.dirname(hipblaslt.__file__)
    dst = tmp_path / "pkg" / "hipblaslt"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    info = (dst / "_build_info.py").read_text()
    for key, value in build_info.items():
        lines = [l for l in info.splitlines() if l.startswith(f"{key} = ")]
        assert lines, key
        info = info.replace(lines[0], f"{key} = r{value!r}")
    (dst / "_build_info.py").write_text(info)
    return str(tmp_path / "pkg")


def test_the_hipblaslt_soname_comes_from_core_not_the_recorded_name(tmp_path):
    # A stale or wrong LIB_NAME doesn't matter: _core's own NEEDED entry says what it binds to.
    pkg = _package_copy(tmp_path, LIB_NAME="libhipblaslt.so.9")
    r = _child_json(_CHILD, PYTHONPATH=pkg)
    _assert_one_of_each(r)


def test_a_renamed_companion_from_another_build_is_still_a_companion(tmp_path):
    lib_dir = os.path.dirname(os.path.realpath(hipblaslt.library.path))
    other = tmp_path / "other-origami.so"
    other.write_bytes(open(os.path.join(lib_dir, _origami_name()), "rb").read())
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        ctypes.CDLL("{other}", mode=ctypes.RTLD_GLOBAL)
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "different builds" in str(e) and "{other}" in str(e), e
        print("refused")
        """,
        LD_LIBRARY_PATH=_loaded_dirs(),
    )
    assert out.endswith("refused")


def test_an_already_loaded_build_time_library_on_another_runtime_warns(tmp_path):
    from hipblaslt import _build_info, _loader

    runtime = _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    copy = tmp_path / _loader.elf_dynamic(runtime).soname
    copy.write_bytes(open(runtime, "rb").read())
    build = os.path.join(_build_info.LIB_DIR, _build_info.LIB_NAME)
    code = (
        "import ctypes\n"
        f"ctypes.CDLL({str(copy)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"ctypes.CDLL({build!r}, mode=ctypes.RTLD_GLOBAL)\n" + _CHILD
    )
    r = _child_json(code, LD_LIBRARY_PATH=_loaded_dirs())
    assert r["source"] == "already loaded" and r["hip_runtime"] == str(copy), r
    assert any(
        str(copy) in w and _build_info.HIP_RUNTIME in w for w in r["warnings"]
    ), r["warnings"]


def test_ld_library_path_cant_supply_the_recorded_runtimes_dependencies(tmp_path):
    # A split install (invoke build): hipBLASLt in one prefix, its HIP runtime in another, both
    # DT_RUNPATH. Another build's HSA on LD_LIBRARY_PATH must not be the runtime's.
    from hipblaslt import _loader

    runtime = os.path.realpath(
        _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    )
    runtime_dir = os.path.dirname(runtime)
    hsa = next(
        n
        for n in _loader.elf_dynamic(runtime).needed
        if n.startswith("libhsa-runtime64")
    )
    if not os.path.isfile(os.path.join(runtime_dir, hsa)):
        pytest.skip(f"{hsa} isn't next to the HIP runtime here")
    (tmp_path / hsa).write_bytes(open(os.path.join(runtime_dir, hsa), "rb").read())
    with _mirror(edits={_lib_name(): _runpath}) as lt, _mirror(
        lib_dir=runtime_dir, edits={os.path.basename(runtime): _runpath}
    ) as core:
        pkg = _package_copy(
            tmp_path,
            LIB_DIR=lt,
            HIP_RUNTIME=os.path.join(core, os.path.basename(runtime)),
        )
        r = _child_json(
            "import sys; sys.modules['rocm_sdk'] = None\n"
            + _CHILD
            + f"print(json.dumps({{'hsa': [p for p in _loader.loaded_libraries() if {hsa!r} in p]}}))\n",
            PYTHONPATH=pkg,
            LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
        )
        assert r["hsa"] and all(p.startswith(core) for p in r["hsa"]), r


def test_an_editable_install_still_reads_what_core_needs(tmp_path):
    # pip install -e: the Python files come from the checkout, and an import hook finds _core
    # in site-packages. The runtime check must still see _core's NEEDED entries.
    import glob
    import importlib.util

    core = importlib.util.find_spec("hipblaslt._core").origin
    # No recorded runtime to fall back on: only _core itself can say what it needs.
    pkg = _package_copy(tmp_path, HIP_RUNTIME="")
    for f in glob.glob(os.path.join(pkg, "hipblaslt", "_core*")):
        os.remove(f)
    fake, other = _hipblaslt_needing_another_runtime(tmp_path)
    out = _run_child(
        f"""
        import importlib.abc, importlib.util, sys, warnings
        warnings.simplefilter("ignore")

        class Redirect(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "hipblaslt._core":
                    return importlib.util.spec_from_file_location(name, {core!r})

        sys.meta_path.insert(0, Redirect())
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "{other}" in str(e), e
        assert sys.modules["hipblaslt._loader"].__file__.startswith({pkg!r})
        assert not any("libamdhip64" in l for l in open("/proc/self/maps"))
        print("refused")
        """,
        PYTHONPATH=pkg,
        HIPBLASLT_PY_LIBRARY=fake,
        LD_LIBRARY_PATH=os.pathsep.join([str(tmp_path), _loaded_dirs()]),
    )
    assert out.endswith("refused")


def test_a_mapped_file_that_isnt_a_library_is_never_opened(tmp_path):
    # A data file mapped by the program, deleted, and a FIFO in its place: the maps still name
    # the path, and opening it would block. The linker's list doesn't have it.
    data = str(tmp_path / "weights.bin")
    out = _run_child(
        f"""
        import mmap, os, warnings
        warnings.simplefilter("ignore")
        with open({data!r}, "wb") as f:
            f.write(b"\\0" * 4096)
        f = open({data!r}, "rb")
        m = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        os.remove({data!r})
        os.mkfifo({data!r})
        import hipblaslt
        from hipblaslt import _loader
        assert {data!r} not in _loader.loaded_libraries()
        print("imported")
        """
    )
    assert out.endswith("imported")


@pytest.mark.gpu
def test_importing_after_hip_has_initialized_returns():
    # hipGetDeviceCount maps the GPU's render node (/dev/dri/renderD128).
    runtime = hipblaslt.library.hip_runtime
    out = _run_child(
        f"""
        import ctypes, warnings
        warnings.simplefilter("ignore")
        hip = ctypes.CDLL({runtime!r}, mode=ctypes.RTLD_GLOBAL)
        n = ctypes.c_int()
        assert hip.hipGetDeviceCount(ctypes.byref(n)) == 0 and n.value > 0, n.value
        import hipblaslt
        from hipblaslt import _loader
        devices = [p for p in _loader.loaded_libraries() if p.startswith("/dev/")]
        assert not devices, devices
        print("imported")
        """
    )
    assert out.endswith("imported")


def test_an_override_through_a_symlink_elsewhere_loads_the_real_file(tmp_path):
    # glibc takes $ORIGIN from the path loaded, so the companions are found only next to the
    # real file.
    real = os.path.realpath(hipblaslt.library.path)
    link = tmp_path / os.path.basename(real)
    link.symlink_to(real)
    r = _import_in_child(HIPBLASLT_PY_LIBRARY=str(link))
    _assert_one_of_each(r)
    assert r["path"] == real and r["hipblaslt"] == [real], r


def test_a_hipblaslt_loaded_by_a_relative_path_is_found_after_a_chdir(tmp_path):
    real = os.path.realpath(hipblaslt.library.path)
    out = _run_child(
        f"""
        import ctypes, os, warnings
        warnings.simplefilter("ignore")
        os.chdir({os.path.dirname(real)!r})
        ctypes.CDLL("./{os.path.basename(real)}", mode=ctypes.RTLD_GLOBAL)
        os.chdir({str(tmp_path)!r})
        import hipblaslt
        assert hipblaslt.library.path == {real!r}, hipblaslt.library
        assert hipblaslt.library.source == "already loaded", hipblaslt.library
        print("bound")
        """
    )
    assert out.endswith("bound")


def test_a_second_hipblaslt_in_another_linker_namespace_is_refused():
    # dlmopen(LM_ID_NEWLM) loads a copy the base namespace's list doesn't show; the maps do.
    with _mirror(copies={_lib_name()}) as mirror:
        copy = os.path.join(mirror, _lib_name())
        out = _run_child(
            f"""
            import ctypes, warnings
            warnings.simplefilter("ignore")
            libc = ctypes.CDLL(None)
            libc.dlmopen.restype = ctypes.c_void_p
            libc.dlmopen.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_int]
            assert libc.dlmopen(-1, {copy.encode()!r}, 2), "dlmopen failed"
            try:
                import hipblaslt
                raise SystemExit("imported")
            except ImportError as e:
                assert "{copy}" in str(e), e
            print("refused")
            """
        )
    assert out.endswith("refused")


def test_a_recorded_runtime_symlinked_from_another_directory_loads(tmp_path):
    # A Spack- or Conda-style view: the recorded runtime is a symlink out of a store.
    from hipblaslt import _loader

    runtime = os.path.realpath(
        _loader.loaded_hip_runtimes(_loader.loaded_libraries(), sys.platform)[0]
    )
    view = tmp_path / "view"
    view.mkdir()
    link = view / _loader.elf_dynamic(runtime).soname
    link.symlink_to(runtime)
    pkg = _package_copy(tmp_path, HIP_RUNTIME=str(link))
    r = _child_json(
        "import sys; sys.modules['rocm_sdk'] = None\n" + _CHILD, PYTHONPATH=pkg
    )
    _assert_one_of_each(r)
    assert r["source"] == "build" and os.path.samefile(r["hip_runtime"], runtime), r
