# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for the pre-commit affected-test selector.

The selector logic is pure Python (no rocisa / HIP / pytest execution), so these
run on any host without a ROCm container.
"""

import importlib.util
import json
import pathlib

import pytest

pytestmark = pytest.mark.unit

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[4]
    / "scripts"
    / "precommit_affected_tests.py"
)
_spec = importlib.util.spec_from_file_location("precommit_affected_tests", _SCRIPT)
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)

TL = hook.TL_REL
P = pathlib.Path


def test_module_dotted_paths():
    assert hook.module_dotted(P("tensilelite/Common/Utilities.py")) == "tensilelite.Common.Utilities"
    assert hook.module_dotted(P("tensilelite/__init__.py")) == "tensilelite"
    assert hook.module_dotted(P("tensilelite/Common/__init__.py")) == "tensilelite.Common"
    assert hook.module_dotted(P("tensilelite/data.yaml")) is None


def test_referenced_modules_collects_imports_and_strings(tmp_path):
    f = tmp_path / "test_sample.py"
    f.write_text(
        "import tensilelite.Common.Utilities\n"
        "from tensilelite.Common import Utilities\n"
        "from . import sibling\n"
        "m = importlib.import_module('tensilelite.Foo.Bar')\n"
        "patch('tensilelite.Baz.qux')\n",
        encoding="utf-8",
    )
    refs = hook.referenced_modules(f)
    assert "tensilelite.Common.Utilities" in refs
    assert "tensilelite.Common" in refs
    assert "tensilelite.Foo.Bar" in refs
    assert "tensilelite.Baz.qux" in refs
    assert "sibling" not in refs


def test_tests_for_module_respects_dotted_boundary():
    index = {
        P("test_a.py"): {"tensilelite.Common.Utilities"},
        P("test_b.py"): {"tensilelite.Common"},
        P("test_c.py"): {"tensilelite.CommonOther"},
        P("test_d.py"): {"tensilelite.Common.Utilities.sub"},
    }
    assert hook.tests_for_module("tensilelite.Common", index) == {
        P("test_a.py"), P("test_b.py"), P("test_d.py")
    }
    assert hook.tests_for_module("tensilelite.Common.Utilities", index) == {
        P("test_a.py"), P("test_d.py")
    }


def test_classify_staged_buckets():
    staged = [
        TL / "pyproject.toml",
        TL / "uv.lock",
        TL / "scripts" / "helper.py",
        TL / "rocisa" / "src.cpp",
        TL / "tensilelite" / "Tests" / "unit" / "conftest.py",
        TL / "tensilelite" / "Tests" / "unit" / "__snapshots__" / "x.ambr",
        TL / "tensilelite" / "Tests" / "unit" / "test_x.py",
        TL / "tensilelite" / "Tests" / "common" / "test_y.py",
        TL / "tensilelite" / "Common" / "Utilities.py",
        TL / "tensilelite" / "Common" / "data.yaml",
    ]
    broad, tests, sources, ignored = hook.classify_staged(staged)
    broad_str = set(broad)
    assert "pyproject.toml" in broad_str
    assert "uv.lock" in broad_str
    assert "scripts/helper.py" in broad_str
    assert "rocisa/src.cpp (native ext)" in broad_str
    assert any("conftest.py" in b for b in broad_str)
    assert any("__snapshots__" in b for b in broad_str)
    assert P("tensilelite/Tests/unit/test_x.py") in tests
    assert sources == [P("tensilelite/Common/Utilities.py")]
    assert any("Tests/common/test_y.py" in b for b in broad_str)
    assert P("tensilelite/Common/data.yaml") in ignored


def test_classify_staged_test_support_triggers_full_suite():
    staged = [
        TL / "tensilelite" / "Tests" / "unit" / "streamk5_test_helpers.py",
        TL / "tensilelite" / "Tests" / "unit" / "characterization" / "_codegen" / "data" / "gfx908" / "BBS.yaml",
    ]
    broad, tests, sources, ignored = hook.classify_staged(staged)
    assert tests == set()
    assert sources == []
    assert ignored == []
    assert all("(test support)" in b for b in broad)
    assert any("streamk5_test_helpers.py" in b for b in broad)
    assert any("BBS.yaml" in b for b in broad)


def test_select_tests_threshold_and_escalation():
    index = {P(f"test_{i}.py"): {"tensilelite.Big"} for i in range(5)}
    index.update({P(f"test_s{i}.py"): {"tensilelite.Small"} for i in range(3)})
    index.update({P(f"test_o{i}.py"): {"tensilelite.Other"} for i in range(2)})
    # total = 10; threshold = 0.40 * 10 = 4.0
    sources = [P("tensilelite/Big.py"), P("tensilelite/Small.py"), P("tensilelite/Ghost.py")]
    selected, escalations = hook.select_tests(sources, index)
    assert selected == {P(f"test_s{i}.py") for i in range(3)}  # 3 hits -> selected
    joined = " ".join(escalations)
    assert "too broad" in joined          # Big: 5 hits > 4 -> escalate
    assert "no referencing tests" in joined  # Ghost: 0 hits -> escalate


def test_select_tests_unmappable_path():
    selected, escalations = hook.select_tests([P("tensilelite/weird")], index={P("t.py"): set()})
    assert selected == set()
    assert any("unmappable path" in e for e in escalations)


def test_failed_test_files_reads_cache(tmp_path):
    cache = tmp_path / ".pytest_cache" / "v" / "cache"
    cache.mkdir(parents=True)
    (cache / "lastfailed").write_text(
        json.dumps({"a.py::t1": True, "a.py::t2": True, "b.py::t": True}),
        encoding="utf-8",
    )
    assert hook.failed_test_files(tmp_path) == ["a.py", "b.py"]


def test_failed_test_files_missing_or_bad(tmp_path):
    assert hook.failed_test_files(tmp_path) == []
    cache = tmp_path / ".pytest_cache" / "v" / "cache"
    cache.mkdir(parents=True)
    (cache / "lastfailed").write_text("{not json", encoding="utf-8")
    assert hook.failed_test_files(tmp_path) == []


def test_diagnose_env_failure_permission(tmp_path):
    out = "error: failed to remove directory `.venv/lib64`: Permission denied (os error 13)"
    lines = hook.diagnose_env_failure(out, tmp_path)
    joined = "\n".join(lines)
    assert "owned by another user" in joined
    assert "uv sync" in joined
    assert "uv sync)" in joined
    assert "TENSILELITE_ROCM_VERSION" not in joined
    assert "rm -rf" in joined


def test_diagnose_env_failure_stale_interpreter(tmp_path):
    out = "warning: Ignoring existing virtual environment linked to non-existent Python interpreter"
    lines = hook.diagnose_env_failure(out, tmp_path)
    joined = "\n".join(lines)
    assert "no longer exists" in joined
    assert "uv sync" in joined
    assert "uv sync)" in joined
    assert "TENSILELITE_ROCM_VERSION" not in joined


def test_diagnose_env_failure_missing_dependency(tmp_path):
    out = "ModuleNotFoundError: No module named 'syrupy'"
    lines = hook.diagnose_env_failure(out, tmp_path)
    joined = "\n".join(lines)
    assert "missing required packages" in joined
    assert "uv sync" in joined
    assert "uv sync)" in joined
    assert "TENSILELITE_ROCM_VERSION" not in joined


def test_diagnose_env_failure_missing_xdist(tmp_path):
    out = "ModuleNotFoundError: No module named 'xdist'"
    lines = hook.diagnose_env_failure(out, tmp_path)
    joined = "\n".join(lines)
    assert "missing required packages" in joined
    assert "uv sync" in joined


def test_diagnose_env_failure_generic(tmp_path):
    lines = hook.diagnose_env_failure("some unrecognized uv error", tmp_path)
    joined = "\n".join(lines)
    assert "could not prepare the test environment" in joined
    assert "uv sync" in joined
    assert "uv sync)" in joined
    assert "TENSILELITE_ROCM_VERSION" not in joined
