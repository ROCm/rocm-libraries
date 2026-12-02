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
