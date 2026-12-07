# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Windows loading: the DLLs _core and an override import, read before anything is loaded."""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

import hipblaslt
from hipblaslt import _loader as L

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="reads PE import tables"
)


def _core_imports() -> list[str]:
    return L.pe_imports(importlib.util.find_spec("hipblaslt._core").origin) or []


def test_core_imports_hipblaslt_and_one_hip_runtime():
    names = [n.lower() for n in _core_imports()]
    assert "libhipblaslt.dll" in names
    assert len([n for n in names if n.startswith("amdhip64")]) == 1, names


def test_an_override_needing_another_hip_runtime_is_refused_before_loading(tmp_path):
    runtime = next(n for n in _core_imports() if n.lower().startswith("amdhip64"))
    other = runtime[:-5] + ("6" if runtime[-5] != "6" else "5") + runtime[-4:]
    data = open(hipblaslt.library.path, "rb").read()
    assert data.count(runtime.encode() + b"\0") == 1, runtime
    fake = tmp_path / "libhipblaslt.dll"
    fake.write_bytes(data.replace(runtime.encode() + b"\0", other.encode() + b"\0"))
    code = textwrap.dedent(
        f"""
        import sys, warnings
        warnings.simplefilter("ignore")
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert {other!r} in str(e), e
        loaded = sys.modules["hipblaslt._loader"].loaded_libraries()
        assert not [p for p in loaded if "hipblaslt" in p.lower() or "amdhip64" in p.lower()], loaded
        print("refused")
        """
    )
    env = dict(os.environ, HIPBLASLT_PY_LIBRARY=str(fake))
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    assert out.stdout.strip().endswith("refused")


def _child(code: str, **env) -> str:
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return out.stdout.strip()


def test_a_dll_is_known_by_its_export_name():
    assert L.pe_export_name(hipblaslt.library.path).lower() == "libhipblaslt.dll"


def test_the_runtime_core_is_bound_to_is_reported():
    runtime = hipblaslt.library.hip_runtime
    assert runtime and os.path.basename(runtime).lower().startswith(
        "amdhip64"
    ), hipblaslt.library


def test_a_renamed_hipblaslt_already_loaded_is_refused_before_a_second_loads(tmp_path):
    lib_dir = os.path.dirname(hipblaslt.library.path)
    runtime_dir = os.path.dirname(hipblaslt.library.hip_runtime)
    mangled = tmp_path / "libhipblaslt-1a2b3c4d.dll"
    mangled.write_bytes(open(hipblaslt.library.path, "rb").read())
    out = _child(
        f"""
        import ctypes, os, sys, warnings
        warnings.simplefilter("ignore")
        os.add_dll_directory({runtime_dir!r}); os.add_dll_directory({lib_dir!r})
        ctypes.WinDLL({str(mangled)!r})
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "another file name" in str(e), e
        loaded = [p.lower() for p in sys.modules["hipblaslt._loader"].loaded_libraries()]
        assert not [p for p in loaded if p.endswith("\\\\libhipblaslt.dll")], loaded
        print("refused")
        """
    )
    assert out.endswith("refused")


def test_a_renamed_override_is_refused_before_loading(tmp_path):
    mangled = tmp_path / "libhipblaslt-1a2b3c4d.dll"
    mangled.write_bytes(open(hipblaslt.library.path, "rb").read())
    out = _child(
        """
        import sys, warnings
        warnings.simplefilter("ignore")
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "another file name" in str(e), e
        loaded = [p.lower() for p in sys.modules["hipblaslt._loader"].loaded_libraries()]
        assert not [p for p in loaded if "libhipblaslt" in p], loaded
        print("refused")
        """,
        HIPBLASLT_PY_LIBRARY=str(mangled),
    )
    assert out.endswith("refused")


def test_a_renamed_hip_runtime_already_loaded_is_refused_before_hipblaslt_loads(
    tmp_path,
):
    runtime = hipblaslt.library.hip_runtime
    mangled = tmp_path / "amdhip64_7-1a2b3c4d.dll"
    mangled.write_bytes(open(runtime, "rb").read())
    out = _child(
        f"""
        import ctypes, os, sys, warnings
        warnings.simplefilter("ignore")
        os.add_dll_directory({os.path.dirname(runtime)!r})
        ctypes.WinDLL({str(mangled)!r})
        try:
            import hipblaslt
            raise SystemExit("imported")
        except ImportError as e:
            assert "already has the HIP runtime" in str(e), e
        loaded = [p.lower() for p in sys.modules["hipblaslt._loader"].loaded_libraries()]
        assert not [p for p in loaded if "libhipblaslt" in p], loaded
        print("refused")
        """
    )
    assert out.endswith("refused")


def test_a_module_list_that_cant_be_read_warns(monkeypatch):
    import ctypes
    import types

    class Failing:
        restype = argtypes = None

        def __call__(self, *args):
            return 0

    real = ctypes.WinDLL
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda name, **kw: (
            types.SimpleNamespace(EnumProcessModules=Failing())
            if name == "psapi"
            else real(name, **kw)
        ),
    )
    with pytest.warns(L.HipblasLtLoadWarning, match="Can't list the process's modules"):
        assert L.loaded_libraries() == []
