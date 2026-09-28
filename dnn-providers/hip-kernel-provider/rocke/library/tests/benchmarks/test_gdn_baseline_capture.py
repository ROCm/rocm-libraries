# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path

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
