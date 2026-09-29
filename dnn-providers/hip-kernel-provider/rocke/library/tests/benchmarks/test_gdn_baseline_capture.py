# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "benchmarks/gfx950/gdn/capture_gdn_decode_baseline.py"
)
_SPEC = importlib.util.spec_from_file_location("gdn_baseline_capture", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
capture = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(capture)


def test_worktree_creation_uses_no_checkout_then_sparse_checkout(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))

        class Result:
            stdout = ""

        return Result()

    monkeypatch.setattr(capture, "_run", fake_run)
    repo = tmp_path / "repo"
    worktree = tmp_path / "worktree"
    capture._create_sparse_worktree(repo, worktree, "deadbeef")

    assert calls == [
        (["git", "worktree", "add", "--detach", "--no-checkout", str(worktree), "deadbeef"], {"cwd": repo}),
        (["git", "sparse-checkout", "init", "--cone"], {"cwd": worktree}),
        (["git", "sparse-checkout", "set", "dnn-providers/hip-kernel-provider/rocke"], {"cwd": worktree}),
        (["git", "checkout", "deadbeef"], {"cwd": worktree}),
    ]


def test_internal_worker_refuses_before_compile_or_artifact_write(
    monkeypatch, tmp_path
):
    import pytest

    compile_called = False
    rows_path = tmp_path / "rows.json"

    def fail_compile(*_):
        nonlocal compile_called
        compile_called = True

    monkeypatch.setitem(
        sys.modules,
        "benchmarks.gfx950.gdn.environment_guard",
        SimpleNamespace(
            validate_environment=lambda: (_ for _ in ()).throw(
                RuntimeError("GDN_ENVIRONMENT_JSON is required")
            )
        ),
    )

    monkeypatch.setattr(capture, "_worker", fail_compile)
    monkeypatch.delenv("GDN_ENVIRONMENT_JSON", raising=False)
    monkeypatch.setenv("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "a" * 40)

    with pytest.raises(RuntimeError, match="GDN_ENVIRONMENT_JSON is required"):
        capture.main(
            [
                "--batches",
                "1",
                "--output-code-dir",
                str(tmp_path / "code"),
                "--internal-worker-root",
                str(tmp_path),
                "--internal-worker-revision",
                "a" * 40,
                "--internal-worker-rows",
                str(rows_path),
            ]
        )

    assert not compile_called
    assert not rows_path.exists()
