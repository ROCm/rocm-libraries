# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A golden run of several LLVM flavors builds each config once
(python_batch_worker.py --flavor, rocke.tests.llvm_flavor_frames).

The batch worker reports one record per config and flavor: a flavor whose
lowering failed, or a config the builder refused, has no output and a failing
exit code; an emitter that refuses the ll-at-flavors mode runs once per
flavor instead; the worker refuses --flavor outside the plain ll mode; and
run_diff refuses a worker whose records come in another flavor order.

They live here rather than beside run_diff.py for the reason
test_differential_golden_routing.py gives: this directory is installed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from rocke.tests import llvm_flavor_frames

# The differential harness is runner tooling, not a package; import it by path.
sys.path.insert(0, str(Path(__file__).resolve().parent / "differential"))
import python_batch_worker
import run_diff

_FLAVORS = ["llvm20", "llvm22"]


def _main_printing(output: str, raises: bool = False):
    """An emitter main that prints ``output`` and returns 0, or raises after
    printing it when ``raises``."""

    def main():
        sys.stdout.write(output)
        if raises:
            raise ValueError("the builder refused the config")
        return 0

    return main


def test_a_failure_frame_is_a_failed_config_at_that_flavor_only():
    first, failing = _FLAVORS
    output = (
        llvm_flavor_frames.LL_AT_FLAVORS_ACKNOWLEDGEMENT
        + llvm_flavor_frames.llvm_flavor_frame(first, "ir text\n")
        + llvm_flavor_frames.llvm_flavor_frame(failing, None)
    )
    records = python_batch_worker._run_one_at_flavors(
        _main_printing(output), Path("fam_emit.py"), 3, _FLAVORS, llvm_flavor_frames
    )
    assert [(r["flavor"], r["idx"]) for r in records] == [(first, 3), (failing, 3)]
    assert records[0]["returncode"] == 0 and records[0]["has_output"]
    assert records[1]["returncode"] == 1 and not records[1]["has_output"]


def test_a_config_the_builder_refuses_fails_at_every_flavor():
    records = python_batch_worker._run_one_at_flavors(
        _main_printing(llvm_flavor_frames.LL_AT_FLAVORS_ACKNOWLEDGEMENT, raises=True),
        Path("fam_emit.py"),
        0,
        _FLAVORS,
        llvm_flavor_frames,
    )
    assert [r["returncode"] for r in records] == [1, 1]
    assert not any(r["has_output"] for r in records)
    assert all("the builder refused the config" in r["stderr"] for r in records)


def test_the_per_flavor_fallback_puts_the_environment_flavor_back(monkeypatch):
    monkeypatch.setenv(python_batch_worker.FLAVOR_ENV, "llvm24")
    seen = []

    def main():
        seen.append(python_batch_worker.os.environ[python_batch_worker.FLAVOR_ENV])
        return 0

    python_batch_worker._run_one_per_flavor(main, Path("fam_emit.py"), 0, _FLAVORS)
    assert seen == _FLAVORS
    assert python_batch_worker.os.environ[python_batch_worker.FLAVOR_ENV] == "llvm24"


def test_an_emitter_that_refuses_the_mode_runs_once_per_flavor(monkeypatch, capsys):
    """An emitter that predates the ll-at-flavors mode refuses it as any mode
    it does not know: the worker asks once, then runs each config in the ll
    mode once per flavor."""
    monkeypatch.delenv(python_batch_worker.FLAVOR_ENV, raising=False)
    calls = []

    def main():
        mode = sys.argv[2]
        flavor = python_batch_worker.os.environ.get(python_batch_worker.FLAVOR_ENV)
        calls.append((mode, flavor))
        if mode != "ll":
            sys.stderr.write(f"unknown mode {mode}\n")
            return 2
        sys.stdout.write(f"ir at {flavor}\n")
        return 0

    status = python_batch_worker._report_at_flavors(
        main, Path("fam_emit.py"), [0, 1], _FLAVORS
    )
    assert status == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(r["idx"], r["flavor"], r["returncode"]) for r in records] == [
        (index, flavor, 0) for index in (0, 1) for flavor in _FLAVORS
    ]
    assert len({r["sha256"] for r in records if r["idx"] == 0}) == len(_FLAVORS)
    assert calls == [
        (llvm_flavor_frames.LL_AT_FLAVORS_MODE, None),
        *(("ll", flavor) for _index in (0, 1) for flavor in _FLAVORS),
    ]


def test_the_worker_refuses_a_flavor_outside_the_ll_mode(tmp_path):
    emitter = tmp_path / "fam_emit.py"
    emitter.write_text("def main():\n    return 0\n")
    result = subprocess.run(
        [
            sys.executable,
            str(run_diff.PYTHON_BATCH_WORKER),
            "--flavor",
            "llvm20",
            str(emitter),
            "ir",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 2
    assert (
        "--flavor failed - mode='ir', expected mode 'll' and no --output-dir, "
        "--canonical or --recheck-failures-in"
    ) in result.stderr


def test_records_in_another_flavor_order_fail_every_flavor(tmp_path, monkeypatch):
    """A stand-in worker that reports the second flavor first."""
    worker = tmp_path / "out_of_order_worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import json
            for flavor in {list(reversed(_FLAVORS))!r}:
                print(json.dumps({{"idx": 0, "flavor": flavor, "returncode": 0,
                                   "has_output": True, "sha256": "x", "stderr": ""}}))
            """
        )
    )
    monkeypatch.setattr(run_diff, "PYTHON_BATCH_WORKER", worker)
    results = run_diff._run_python_batch_at_flavors(
        "fam", [0], "ll", tmp_path, False, False, _FLAVORS
    )
    assert set(results) == set(_FLAVORS)
    for result in results.values():
        assert result.error == (
            "invalid batch worker response: batch worker returned different "
            "LLVM flavor"
        )
