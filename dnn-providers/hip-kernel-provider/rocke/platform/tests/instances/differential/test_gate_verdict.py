# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the byte-identity gate's pass/fail rule (run_diff.py).

The gate prints "RESULT: GREEN - ... byte-identical to Python" on a zero exit
code, so every way the runner can exit zero is a sentence the gate asserts.
These tests pin the rule to the dashboards it is allowed to say that about.

Lives beside its subject: the differential harness needs a compiler and the
source tree, so CMake excludes this directory from the installed test tree, and
a test that imports ``run_diff`` has to be excluded with it. These tests
therefore run in ``run_all.py``'s pytest pass over the source tree -- the same
lane that runs the gate itself -- and not in the installed ctest lane.

Host-only. ``gate_verdict`` and ``family_status`` are pure over their arguments,
and the tests that drive ``run_family``/``main`` stub out every subprocess.
Nothing here builds an archive, compiles an emitter, or needs a GPU -- though
importing ``run_diff`` does create its /tmp working dir.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

# The differential harness is runner tooling, not a package; import it the way
# its other callers do (see ir_artifact_diff.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_diff  # noqa: E402 -- after sys.path shim
import ir_artifact_diff  # noqa: E402
from run_diff import (  # noqa: E402
    DRIFT_VERDICTS,
    GATE_FAIL,
    GATE_PASS,
    family_status,
    gate_verdict,
)


def pre_fix_exit_code(results):
    """run_diff.py's old rule: fail only on DRIFT, pass everything else.

    Kept as the baseline each regression test measures against. A test that only
    asserts the new rule fails cannot tell a real fix from a status name that
    was always failing; asserting this returns 0 on the same dashboard proves
    the case is one the shipped runner used to wave through.

    Scoped to run_diff.py's exit code. check_byte_identity.py separately grepped
    its stdout for COMPILE_FAIL, so that one status was already fatal a layer
    up -- this change moves the rule into the exit code and drops the grep.
    """
    return 1 if [r for r in results if r["status"] == "DRIFT"] else 0


def green(family, n=4):
    return {"family": family, "status": "GREEN", "n": n, "bad": 0, "canon": 0}


def batch(*emissions, error=None):
    return run_diff.BatchResult(list(emissions), error)


class TestGateVerdict(unittest.TestCase):
    """The pass/fail rule over a whole dashboard."""

    def assert_newly_failing(self, results):
        """The dashboard passed the old rule and fails the new one."""
        self.assertEqual(pre_fix_exit_code(results), 0, "not a regression case")
        exit_code, failures = gate_verdict(results)
        self.assertEqual(exit_code, 1)
        return failures

    def test_the_two_partitions_are_disjoint(self):
        # "Named in exactly one of these two maps" is the whole claim, and
        # gate_verdict consults GATE_FAIL first -- so an overlapping key would
        # silently shadow its GATE_PASS entry and read as classified twice.
        self.assertEqual(set(GATE_PASS) & set(GATE_FAIL), set())

    def test_clean_dashboard_passes(self):
        results = [green("gemm_fp16"), green("conv_fwd"), green("attention_tiled")]
        self.assertEqual(gate_verdict(results), (0, []))

    def test_a_run_with_no_families_fails(self):
        # The whole-run form of NO_CONFIGS: --only matched nothing, or the
        # parity dirs are missing. Exiting 0 here claims byte-identity over an
        # empty set.
        exit_code, failures = gate_verdict([])
        self.assertEqual(exit_code, 1)
        self.assertEqual(failures[0].status, "NO_FAMILIES")

    def test_range_drift_fails(self):
        # One engine stopped emitting configs before the other: the two
        # disagree about how many kernels exist.
        results = [
            green("gemm_fp16"),
            {
                "family": "conv_fwd",
                "status": "RANGE_DRIFT",
                "n": 3,
                "bad": 0,
                "canon": 0,
                "range_drift": {"idx": 3, "c_end": True, "p_end": False},
            },
        ]
        failures = self.assert_newly_failing(results)
        self.assertEqual([f.family for f in failures], ["conv_fwd"])
        self.assertIn("C++ ended first", failures[0].reason)

    def test_family_that_compared_nothing_fails(self):
        # Zero configs is a vacuous pass, not a clean one.
        results = [
            green("gemm_fp16"),
            {"family": "conv_fwd", "status": "NO_CONFIGS", "n": 0, "bad": 0},
        ]
        failures = self.assert_newly_failing(results)
        self.assertEqual([f.family for f in failures], ["conv_fwd"])

    def test_family_that_only_rejected_fails(self):
        # Configs were sampled but no bytes were ever compared.
        results = [{"family": "conv_fwd", "status": "ALL_REJECTED", "n": 6, "bad": 0}]
        self.assert_newly_failing(results)

    def test_unrecognized_status_fails(self):
        # The generator of the others: a status nobody classified. This is what
        # a future batching status would arrive as.
        results = [green("gemm_fp16"), {"family": "conv_fwd", "status": "BATCH_SHORT"}]
        failures = self.assert_newly_failing(results)
        self.assertEqual(failures[0][:2], ("conv_fwd", "BATCH_SHORT"))
        self.assertIn("unrecognized", failures[0].reason)

    def test_compile_fail_fails(self):
        # A family that did not build compared nothing, while the gate's GREEN
        # line claims "engine builds".
        results = [{"family": "conv_fwd", "status": "COMPILE_FAIL", "configs": []}]
        self.assert_newly_failing(results)

    def test_drift_still_fails(self):
        results = [
            green("gemm_fp16"),
            {"family": "conv_fwd", "status": "DRIFT", "n": 6, "bad": 2, "canon": 0},
        ]
        exit_code, failures = gate_verdict(results)
        self.assertEqual(exit_code, 1)
        self.assertIn("2 of 6", failures[0].reason)

    def test_canon_only_passes(self):
        results = [{"family": "gemm_fp16", "status": "CANON_ONLY", "n": 4, "bad": 0}]
        self.assertEqual(gate_verdict(results), (0, []))

    def test_mode_unsupported_passes(self):
        # A family whose output has no IR form (conv_abi) has nothing to compare
        # in ir mode. It passes, and uncompared_families() names it so the
        # summary does not hide it. TestLlModeInvariant pins that ll mode cannot
        # produce the status.
        results = [{"family": "conv_fwd", "status": "MODE_UNSUPPORTED", "mode": "ir"}]
        self.assertEqual(gate_verdict(results), (0, []))

    def test_uncompared_families_names_only_the_passes_that_compared_nothing(self):
        results = [
            {"family": "conv_abi", "status": "MODE_UNSUPPORTED", "mode": "ir"},
            {"family": "gemm_fp16", "status": "GREEN", "n": 4, "bad": 0},
            {"family": "gemm_bf16", "status": "CANON_ONLY", "n": 4, "bad": 0},
            {"family": "gemm_fp8", "status": "DRIFT", "n": 4, "bad": 1},
        ]
        self.assertEqual(
            run_diff.uncompared_families(results),
            [
                run_diff.UncomparedFamily(
                    "conv_abi", "MODE_UNSUPPORTED", GATE_PASS["MODE_UNSUPPORTED"]
                )
            ],
        )

    def test_every_uncompared_status_is_a_pass(self):
        # A failing status is already reported as a failure; listing it again
        # as "not compared" would only blur the two blocks.
        self.assertTrue(set(run_diff.GATE_PASS_UNCOMPARED) <= set(GATE_PASS))

    def test_every_failure_is_reported_not_just_the_first(self):
        results = [
            {
                "family": "a",
                "status": "RANGE_DRIFT",
                "range_drift": {"idx": 1, "c_end": False, "p_end": True},
            },
            green("b"),
            {"family": "c", "status": "NO_CONFIGS", "n": 0},
        ]
        _, failures = gate_verdict(results)
        self.assertEqual([f.family for f in failures], ["a", "c"])

    def test_evidence_is_omitted_rather_than_guessed(self):
        # A record carrying no end-of-range evidence must not name an engine.
        # Guessing which side truncated prints a confident falsehood.
        _, failures = gate_verdict(
            [{"family": "a", "status": "RANGE_DRIFT", "range_drift": {"idx": 1}}]
        )
        self.assertNotIn("ended first", failures[0].reason)


class TestFamilyStatus(unittest.TestCase):
    """The per-family ladder that produces the statuses the gate rules on."""

    @staticmethod
    def configs(*verdicts):
        return [{"idx": i, "verdict": v} for i, v in enumerate(verdicts)]

    def test_all_identical_is_green(self):
        self.assertEqual(
            family_status(self.configs("IDENTICAL", "IDENTICAL"), None),
            ("GREEN", 0, 0),
        )

    def test_no_configs_is_not_green(self):
        self.assertEqual(family_status([], None).status, "NO_CONFIGS")

    def test_a_family_that_only_rejected_is_not_green(self):
        # n > 0, nothing byte-compared: NO_CONFIGS one config-list longer.
        self.assertEqual(
            family_status(self.configs("BOTH_REJECTED", "BOTH_REJECTED"), None).status,
            "ALL_REJECTED",
        )

    def test_canon_equal_alone_is_canon_only(self):
        # Without this the rung is unpinned: delete it and the family falls
        # through to GREEN, silently erasing the SSA-id-numbering signal.
        self.assertEqual(
            family_status(self.configs("CANON_EQUAL"), None), ("CANON_ONLY", 0, 1)
        )

    def test_short_range_is_range_drift(self):
        rd = {"idx": 2, "c_end": True, "p_end": False}
        self.assertEqual(
            family_status(self.configs("IDENTICAL", "IDENTICAL"), rd).status,
            "RANGE_DRIFT",
        )

    def test_short_range_outranks_canon_only(self):
        # A family can differ only in SSA-id numbering *and* be truncated; the
        # truncation is the finding, and CANON_ONLY passes the gate.
        rd = {"idx": 1, "c_end": False, "p_end": True}
        self.assertEqual(
            family_status(self.configs("CANON_EQUAL"), rd).status, "RANGE_DRIFT"
        )

    def test_drift_outranks_short_range(self):
        rd = {"idx": 1, "c_end": True, "p_end": False}
        status, nbad, _ = family_status(self.configs("MISMATCH"), rd)
        self.assertEqual((status, nbad), ("DRIFT", 1))

    def test_every_drift_verdict_counts_as_drift(self):
        # Driven off DRIFT_VERDICTS itself, so a verdict added there is covered
        # here without anyone remembering to update this list.
        self.assertTrue(DRIFT_VERDICTS)
        for verdict in DRIFT_VERDICTS:
            with self.subTest(verdict=verdict):
                self.assertEqual(
                    family_status(self.configs(verdict), None).status, "DRIFT"
                )

    def test_rejects_alongside_a_comparison_are_green(self):
        # Both engines rejecting the same spec is agreement, not drift -- as
        # long as something else in the family was actually compared.
        self.assertEqual(
            family_status(self.configs("BOTH_REJECTED", "IDENTICAL"), None).status,
            "GREEN",
        )


class TestDifferentialConcurrency(unittest.TestCase):
    """Independent emitters and families consume the bounded CPU budget."""

    def test_native_configs_and_python_batch_overlap_in_diagnostic_mode(self):
        barrier = threading.Barrier(2)

        def emit_batch(*_args, **_kwargs):
            barrier.wait(timeout=5)
            return batch(
                run_diff.Emission(0, True, "raw", "", "canonical"),
                run_diff.Emission(2, False, None, "unknown config"),
            )

        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", side_effect=emit_batch
            ):
                with mock.patch.object(
                    run_diff, "_run_python_batch", side_effect=emit_batch
                ):
                    with mock.patch.object(run_diff, "available_cpus", return_value=2):
                        result = run_diff.run_family(
                            "gemm", Path("archive.a"), "ir", canonical=True
                        )
        self.assertEqual(result["status"], "GREEN")
        self.assertEqual(result["n"], 1)

    def test_timeout_fails_the_family_without_trying_more_configs(self):
        timeout = batch(run_diff.Emission(124, False, None, "TIMEOUT"))
        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", return_value=timeout
            ) as native_configs:
                with mock.patch.object(
                    run_diff, "_run_python_batch", return_value=timeout
                ) as python_batch:
                    result = run_diff.run_family("gemm", Path("archive.a"), "ll")
        self.assertEqual(result["status"], "DRIFT")
        self.assertEqual(result["configs"][0]["verdict"], "TIMEOUT")
        native_configs.assert_called_once()
        python_batch.assert_called_once()

    def test_truncated_batch_fails_closed(self):
        success = run_diff.Emission(0, True, "same", "")
        ended = run_diff.Emission(2, False, None, "unknown config")
        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", return_value=batch(success)
            ):
                with mock.patch.object(
                    run_diff, "_run_python_batch", return_value=batch(success, ended)
                ):
                    result = run_diff.run_family("gemm", Path("archive.a"), "ll")
        self.assertEqual(result["status"], "BATCH_INCOMPLETE")
        self.assertIn("native returned 1 records", result["error"])

    def test_noncanonicalizable_equal_output_is_canon_error(self):
        # Equal bytes without a canonical form give no canonical hash: the
        # config fails and records no reference, never its raw bytes.
        raw_sha = run_diff.sh(b"identical but not canonicalizable")
        invalid = run_diff.Emission(
            0,
            True,
            raw_sha,
            "",
            canonical_error="invalid test IR",
        )
        ended = run_diff.Emission(2, False, None, "unknown config")
        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", return_value=batch(invalid, ended)
            ):
                with mock.patch.object(
                    run_diff, "_run_python_batch", return_value=batch(invalid, ended)
                ):
                    result = run_diff.run_family(
                        "gemm", Path("archive.a"), "ir", canonical=True
                    )
        self.assertEqual(result["status"], "DRIFT")
        self.assertEqual(result["configs"][0]["verdict"], "CANON_ERROR")
        self.assertEqual(result["configs"][0]["ref_sha"], None)
        self.assertEqual(run_diff.collect_ref_shas([result]), {})

    def test_noncanonicalizable_differing_output_is_canon_error(self):
        c_invalid = run_diff.Emission(
            0,
            True,
            run_diff.sh(b"C++ output"),
            "",
            canonical_error="invalid test C++ IR",
        )
        p_invalid = run_diff.Emission(
            0,
            True,
            run_diff.sh(b"Python output"),
            "",
            canonical_error="invalid test Python IR",
        )
        ended = run_diff.Emission(2, False, None, "unknown config")
        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", return_value=batch(c_invalid, ended)
            ):
                with mock.patch.object(
                    run_diff, "_run_python_batch", return_value=batch(p_invalid, ended)
                ):
                    result = run_diff.run_family(
                        "gemm", Path("archive.a"), "ir", canonical=True
                    )
        self.assertEqual(result["status"], "DRIFT")
        self.assertEqual(result["configs"][0]["verdict"], "CANON_ERROR")

    def test_malformed_batch_reports_its_fatal_diagnostic(self):
        success = run_diff.Emission(0, True, "same", "")
        ended = run_diff.Emission(2, False, None, "unknown config")
        malformed = "invalid batch worker response: malformed JSON"
        with mock.patch.object(
            run_diff, "compile_c", return_value=(Path("emit_c"), "")
        ):
            with mock.patch.object(
                run_diff, "_run_native_configs", return_value=batch(success, ended)
            ):
                with mock.patch.object(
                    run_diff,
                    "_run_python_batch",
                    return_value=batch(error=malformed),
                ):
                    result = run_diff.run_family("gemm", Path("archive.a"), "ll")
        self.assertEqual(result["status"], "BATCH_INCOMPLETE")
        self.assertIn("invalid batch worker response", result["error"])

    def test_families_overlap_but_dashboard_order_stays_stable(self):
        barrier = threading.Barrier(2)

        def run_family(name, *_args, **_kwargs):
            barrier.wait(timeout=5)
            return {
                "family": name,
                "status": "GREEN",
                "n": 1,
                "bad": 0,
                "canon": 0,
                "configs": [],
            }

        families = [("first", Path("a")), ("second", Path("b"))]
        with mock.patch.object(run_diff, "run_family", side_effect=run_family):
            with mock.patch.object(run_diff, "_print_family_result"):
                results = run_diff._run_families(
                    families, Path("archive.a"), "ll", family_workers=2
                )
        self.assertEqual([result["family"] for result in results], ["first", "second"])


class TestBatchAndBuildReuse(unittest.TestCase):
    """The gating lane removes imports and native rebuilds, not coverage."""

    def test_python_batch_imports_one_emitter_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fake_emit.py").write_text(
                "import sys\n"
                "calls = 0\n"
                "def main():\n"
                "    global calls\n"
                "    idx = int(sys.argv[1])\n"
                "    if idx == 2:\n"
                "        raise SystemExit(f'unknown config index {idx}')\n"
                "    calls += 1\n"
                "    sys.stdout.write(f'{idx}:{calls}')\n"
                "    return 0\n"
            )
            result = run_diff._run_python_batch("fake", [0, 1, 2], src_dir=root)
        self.assertIsNone(result.error)
        self.assertEqual(
            [emission.output_sha for emission in result.emissions[:2]],
            [
                hashlib.sha256(b"0:1").hexdigest(),
                hashlib.sha256(b"1:2").hexdigest(),
            ],
        )
        self.assertTrue(run_diff.is_end_emission(result.emissions[2]))

    def test_each_family_and_flavor_pair_emits_for_its_own_flavor(self):
        # One pool runs every (family, flavor) pair, so each emitter must get
        # its flavor from its own environment, not from this process's.
        flavors = list(run_diff._llvm_flavors())[:2]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("first", "second"):
                (root / f"{name}_emit.py").write_text(
                    "import os, sys\n"
                    "def main():\n"
                    "    idx = int(sys.argv[1])\n"
                    "    if idx == 1:\n"
                    "        raise SystemExit(f'unknown config index {idx}')\n"
                    f"    sys.stdout.write('{name}:' + os.environ['ROCKE_LLVM_FLAVOR'])\n"
                    "    return 0\n"
                )
            families = [("first", root), ("second", root)]
            with mock.patch.dict(os.environ, {"ROCKE_LLVM_FLAVOR": "not-a-flavor"}):
                results = run_diff.python_reference_families(
                    families, flavors, "ll", False, 4, config_ends={}
                )
                self.assertEqual(os.environ["ROCKE_LLVM_FLAVOR"], "not-a-flavor")
        self.assertEqual(sorted(results), sorted(flavors))
        for flavor in flavors:
            shas, errors = results[flavor]
            self.assertEqual(errors, [])
            self.assertEqual(
                shas,
                {
                    name: {"0": hashlib.sha256(f"{name}:{flavor}".encode()).hexdigest()}
                    for name in ("first", "second")
                },
            )

    def test_selecting_a_flavor_leaves_this_process_environment_alone(self):
        flavor = run_diff._llvm_flavors()[0]
        with mock.patch.dict(os.environ):
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
            self.assertEqual(run_diff.selected_llvm_flavor(flavor), flavor)
            self.assertNotIn("ROCKE_LLVM_FLAVOR", os.environ)
            self.assertEqual(run_diff.emitter_env(flavor)["ROCKE_LLVM_FLAVOR"], flavor)
            self.assertNotIn("ROCKE_LLVM_FLAVOR", run_diff.emitter_env(None))

    def test_python_timeout_is_per_config_not_per_family(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fake_emit.py").write_text(
                "import sys\n"
                "import time\n"
                "def main():\n"
                "    time.sleep(0.16)\n"
                "    sys.stdout.write(sys.argv[1])\n"
                "    return 0\n"
            )
            with mock.patch.object(run_diff, "TIMEOUT", 0.4):
                result = run_diff._run_python_batch("fake", [0, 1, 2], src_dir=root)
        self.assertIsNone(result.error)
        self.assertEqual(len(result.emissions), 3)
        self.assertTrue(all(emission.returncode == 0 for emission in result.emissions))

    def test_malformed_worker_output_remains_a_batch_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fake_emit.py").write_text(
                "print('not protocol json')\n" "def main():\n" "    return 0\n"
            )
            result = run_diff._run_python_batch("fake", [0, 1], src_dir=root)
        self.assertEqual(result.emissions, [])
        self.assertIn("invalid batch worker response", result.error)

    def test_native_emitter_rebuilds_only_when_an_input_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            include = root / "include"
            source.mkdir()
            include.mkdir()
            (source / "fake_emit.c").write_text("int main() { return 0; }\n")
            (include / "api.h").write_text("#define API 1\n")
            archive = root / "librocke_core.a"
            archive.write_bytes(b"archive")
            compiler = root / "c++"
            compiler.write_bytes(b"compiler")
            calls = []

            def compile_emitter(command, **_kwargs):
                calls.append(command)
                Path(command[command.index("-o") + 1]).touch()
                return mock.Mock(returncode=0, stderr="")

            run_diff._BUILD_INPUT_DIGESTS.clear()
            with mock.patch.object(run_diff, "INCLUDE", include):
                with mock.patch.object(
                    run_diff.shutil, "which", return_value=str(compiler)
                ):
                    with mock.patch.object(
                        run_diff.subprocess, "run", side_effect=compile_emitter
                    ):
                        executable, _ = run_diff.compile_c(
                            "fake", archive, src_dir=source
                        )
                        run_diff.compile_c("fake", archive, src_dir=source)
                        (source / "fake_emit.c").write_text(
                            "int main() { return 1; }\n"
                        )
                        run_diff.compile_c("fake", archive, src_dir=source)
                        archive.write_bytes(b"changed archive")
                        # Shared inputs are immutable during one gate; clear
                        # the process memo to model the next invocation.
                        run_diff._BUILD_INPUT_DIGESTS.clear()
                        run_diff.compile_c("fake", archive, src_dir=source)
                        (include / "api.h").write_text("#define API 200\n")
                        run_diff._BUILD_INPUT_DIGESTS.clear()
                        run_diff.compile_c("fake", archive, src_dir=source)
                        compiler.write_bytes(b"changed compiler")
                        run_diff._BUILD_INPUT_DIGESTS.clear()
                        run_diff.compile_c("fake", archive, src_dir=source)
            cache_dir = root / "rocke_diff_emitters"
            self.assertEqual(executable.parent, cache_dir)
            self.assertEqual(len(calls), 5)
            self.assertTrue(
                all(Path(command[-1]).parent == cache_dir for command in calls)
            )

    def test_native_compile_timeout_cleans_partial_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            include = root / "include"
            source.mkdir()
            include.mkdir()
            (source / "fake_emit.c").write_text("int main() { return 0; }\n")
            archive = root / "librocke_core.a"
            archive.write_bytes(b"archive")
            run_diff._BUILD_INPUT_DIGESTS.clear()
            with mock.patch.object(run_diff, "INCLUDE", include):
                with mock.patch.object(run_diff.shutil, "which", return_value=None):
                    with mock.patch.object(
                        run_diff.subprocess,
                        "run",
                        side_effect=subprocess.TimeoutExpired("c++", 1),
                    ):
                        executable, error = run_diff.compile_c(
                            "fake", archive, src_dir=source
                        )
            self.assertIsNone(executable)
            self.assertIn("TIMEOUT", error)
            self.assertEqual(list((root / "rocke_diff_emitters").glob("*.tmp")), [])


class TestLlModeInvariant(unittest.TestCase):
    """The ll lane, which every family supports, cannot report MODE_UNSUPPORTED."""

    def test_ll_mode_never_reports_mode_unsupported(self):
        # An emitter that fumbles argv prints a usage line. In ir/verify that
        # reads as the family refusing the mode; in ll, which every family
        # supports, it must not be able to masquerade as one.
        usage = (2, b"", "usage: gemm_emit <idx> [mode]")

        def status(mode):
            with mock.patch.multiple(
                run_diff,
                compile_c=mock.DEFAULT,
                _run_native_configs=mock.DEFAULT,
                _run_python_batch=mock.DEFAULT,
            ) as m:
                m["compile_c"].return_value = (Path("emit_c"), "")
                usage_emissions = [
                    run_diff.Emission(2, False, None, usage[2])
                ] * run_diff.MAX_CFG
                m["_run_native_configs"].return_value = run_diff.BatchResult(
                    usage_emissions
                )
                m["_run_python_batch"].return_value = run_diff.BatchResult(
                    usage_emissions
                )
                return run_diff.run_family("gemm", Path("archive.a"), mode)["status"]

        self.assertEqual(status("ir"), "MODE_UNSUPPORTED")
        ll = status("ll")
        self.assertNotEqual(ll, "MODE_UNSUPPORTED")
        # It compared nothing, so it must not pass under another name either.
        self.assertIn(ll, GATE_FAIL)


class TestRefusalComparison(unittest.TestCase):
    """A config both engines refuse passes only with the same message in a
    family whose refusals are compared."""

    MESSAGE = "CoalescedTileLoader: async copy needs 16-byte elements"

    @staticmethod
    def native(line):
        return run_diff.Emission(1, False, None, f"some context\n{line}\n")

    @staticmethod
    def python(line):
        traceback = 'Traceback (most recent call last):\n  File "x.py"\n'
        return run_diff.Emission(1, False, None, traceback + line + "\n")

    def verdict(self, native_line, python_line, compare_refusals=True):
        verdict, _ = run_diff.classify_emissions(
            self.native(native_line), self.python(python_line), compare_refusals
        )
        return verdict

    def test_the_same_message_is_both_rejected(self):
        self.assertEqual(
            self.verdict(
                f"builder error: {self.MESSAGE}", f"ValueError: {self.MESSAGE}"
            ),
            "BOTH_REJECTED",
        )

    def test_a_different_message_or_failure_is_a_refusal_mismatch(self):
        for native_line, python_line in (
            (f"builder error: {self.MESSAGE}", "ValueError: another reason"),
            (f"build failed: {self.MESSAGE}", f"ValueError: {self.MESSAGE}"),
            (f"builder error: {self.MESSAGE}", f"SystemExit: {self.MESSAGE}"),
            (f"builder error: {self.MESSAGE}", "unknown config 3"),
        ):
            with self.subTest(native=native_line, python=python_line):
                self.assertEqual(
                    self.verdict(native_line, python_line), "REFUSAL_MISMATCH"
                )
                self.assertIn("REFUSAL_MISMATCH", run_diff.DRIFT_VERDICTS)
                # A family whose refusals are not compared keeps passing them.
                self.assertEqual(
                    self.verdict(native_line, python_line, False), "BOTH_REJECTED"
                )

    def test_a_compared_family_drifts_on_a_reworded_refusal(self):
        identical = run_diff.Emission(0, True, "same", "")
        end = run_diff.Emission(1, False, None, "unknown config 2\n")
        native = [identical, self.native(f"builder error: {self.MESSAGE}"), end]
        python = [identical, self.python("ValueError: reworded"), end]
        compared = min(run_diff.REFUSAL_COMPARED_FAMILIES)
        for family, status in ((compared, "DRIFT"), ("not_compared", "GREEN")):
            with self.subTest(family=family):
                with mock.patch.multiple(
                    run_diff,
                    compile_c=mock.DEFAULT,
                    _run_native_configs=mock.DEFAULT,
                    _run_python_batch=mock.DEFAULT,
                    # No pinned rejections: they are not under test, and the
                    # made-up uncompared family has no emitter to read them from.
                    expected_rejections=mock.DEFAULT,
                ) as m:
                    m["compile_c"].return_value = (Path("emit_c"), "")
                    m["expected_rejections"].return_value = {}
                    m["_run_native_configs"].return_value = batch(*native)
                    m["_run_python_batch"].return_value = batch(*python)
                    result = run_diff.run_family(family, Path("archive.a"), "ll")
                self.assertEqual(result["status"], status)
                if status == "DRIFT":
                    record = result["configs"][1]
                    self.assertEqual(record["verdict"], "REFUSAL_MISMATCH")
                    self.assertIn(self.MESSAGE, record["c_error"])
                    self.assertIn("reworded", record["p_error"])

    def test_every_compared_family_is_a_parity_family(self):
        names = {name for name, _ in run_diff.find_families()}
        self.assertLessEqual(run_diff.REFUSAL_COMPARED_FAMILIES, names)


class TestModeRejection(unittest.TestCase):
    """Only the emitter's own refusal of a mode counts as MODE_UNSUPPORTED.

    A config that raises exits 1 with a traceback, and a traceback can contain
    any text: file paths, and on newer Pythons the whole multi-line call that
    failed, including an emitter's `usage="usage: ..."` argument. Reading that
    as a refused mode used to drop the whole family from the golden."""

    TRACEBACK = (
        "Traceback (most recent call last):\n"
        '  File "/src/usage/parity/conv_emit.py", line 9, in main\n'
        "    return run_emit(\n"
        '        usage="usage: conv_emit.py <config_index> [ll|ir|verify]\\n",\n'
        "    )\n"
        "ValueError: invalid conv spec for gfx950: tile does not divide\n"
    )

    def test_the_emitters_refusal_is_recognized(self):
        for message in ("unknown mode 'ir'\n", "usage: gemm_emit <idx> [mode]\n"):
            with self.subTest(message=message):
                emission = run_diff.Emission(2, False, None, message)
                self.assertTrue(run_diff.mode_unsupported(emission))

    def test_a_failing_config_is_not_a_refused_mode(self):
        emission = run_diff.Emission(1, False, None, self.TRACEBACK)
        self.assertFalse(run_diff.mode_unsupported(emission))

    def test_a_refusal_needs_the_usage_exit_status_and_no_output(self):
        refused = "unknown mode 'ir'\n"
        self.assertFalse(
            run_diff.mode_unsupported(run_diff.Emission(1, False, None, refused))
        )
        self.assertFalse(
            run_diff.mode_unsupported(run_diff.Emission(2, True, "sha", refused))
        )
        # Earlier lines do not count; the refusal is the last thing printed.
        self.assertFalse(
            run_diff.mode_unsupported(
                run_diff.Emission(2, False, None, refused + "error: bad index\n")
            )
        )

    def reference_shas(self, emissions):
        """python_reference_shas of family conv, canonical ir, at the
        emitter's own flavor, from one batch of ``emissions``: that flavor's
        hashes and the error."""
        with mock.patch.object(
            run_diff,
            "_run_python_batch_at_flavors",
            return_value={None: run_diff.BatchResult(emissions)},
        ):
            hashes, error = run_diff.python_reference_shas(
                "conv", "ir", True, Path(".")
            )
        return hashes.get(None, {}), error

    def test_a_failing_config_keeps_its_family_in_the_golden(self):
        end = run_diff.Emission(1, False, None, "unknown config 2\n")
        shas, error = self.reference_shas(
            [
                run_diff.Emission(0, True, "out0", "", canonical_sha="canon0"),
                run_diff.Emission(1, False, None, self.TRACEBACK),
                end,
            ]
        )
        self.assertIsNone(error)
        self.assertEqual(shas, {"0": "canon0"})

    def test_an_output_without_a_canonical_form_fails_the_family(self):
        # Its raw hash is not recorded or checked in place of a canonical one.
        shas, error = self.reference_shas(
            [
                run_diff.Emission(0, True, "out0", "", canonical_sha="canon0"),
                run_diff.Emission(
                    0, True, "out1", "", canonical_error="ValueError: bad header"
                ),
                run_diff.Emission(1, False, None, "unknown config 2\n"),
            ]
        )
        self.assertEqual(shas, {"0": "canon0"})
        self.assertEqual(error, "config 1: no canonical form: ValueError: bad header")

    def test_a_refused_mode_records_nothing_for_the_family(self):
        shas, error = self.reference_shas(
            [run_diff.Emission(2, False, None, "unknown mode 'ir'\n")]
        )
        self.assertEqual((shas, error), ({}, None))


class TestMainReturnsTheGateVerdict(unittest.TestCase):
    """The pure rule is only a gate if main() actually returns it."""

    def drive_main(self, family_record, tmp, extra=()):
        archive = tmp / "librocke_core.a"
        archive.touch()
        argv = [
            "run_diff.py",
            "--archive",
            str(archive),
            "--json",
            str(tmp / "dashboard.json"),
            *extra,
        ]
        families = [("fake", tmp)] if family_record else []
        with mock.patch.object(run_diff, "find_families", return_value=families):
            with mock.patch.object(run_diff, "archive_build_id", return_value="stub"):
                with mock.patch.object(
                    run_diff, "run_family", return_value=family_record
                ):
                    with mock.patch.object(sys, "argv", argv):
                        return run_diff.main()

    def test_a_range_drift_family_exits_nonzero(self):
        with TemporaryDirectory() as d:
            self.assertEqual(
                self.drive_main(
                    {
                        "family": "fake",
                        "status": "RANGE_DRIFT",
                        "n": 1,
                        "bad": 0,
                        "canon": 0,
                        "range_drift": {"idx": 1, "c_end": True, "p_end": False},
                        "configs": [],
                    },
                    Path(d),
                ),
                1,
            )

    def test_a_green_family_exits_zero(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            code = self.drive_main(
                {
                    "family": "fake",
                    "status": "GREEN",
                    "n": 1,
                    "bad": 0,
                    "canon": 0,
                    "range_drift": None,
                    "configs": [{"idx": 0, "verdict": "IDENTICAL", "ref_sha": "ab"}],
                },
                tmp,
            )
            self.assertEqual(code, 0)
            # And the dashboard it wrote is the one that verdict came from.
            self.assertEqual(
                gate_verdict(json.loads((tmp / "dashboard.json").read_text())), (0, [])
            )

    def test_a_record_refuses_output_without_a_canonical_form(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            golden = tmp / "golden.json"
            record = {
                "family": "fake",
                "status": "DRIFT",
                "n": 2,
                "bad": 1,
                "canon": 0,
                "range_drift": None,
                "configs": [
                    {"idx": 0, "verdict": "IDENTICAL", "ref_sha": "ab"},
                    {
                        "idx": 1,
                        "verdict": "CANON_ERROR",
                        "ref_sha": None,
                        "c_rc": 0,
                        "p_rc": 0,
                    },
                ],
            }
            extra = [
                "--mode",
                "ir",
                "--canonical",
                "--record-golden",
                "--golden-file",
                str(golden),
            ]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = self.drive_main(record, tmp, extra)
            self.assertEqual(code, 1)
            self.assertIn("output with no canonical form: fake[1]", out.getvalue())
            self.assertFalse(golden.exists())

    def test_discovering_no_families_exits_nonzero(self):
        with TemporaryDirectory() as d:
            self.assertEqual(self.drive_main(None, Path(d)), 1)

    def test_a_golden_run_that_selects_no_family_exits_nonzero(self):
        # A misspelled --only selects nothing: the check must not print
        # GOLDEN OK over zero configs, and a record must not touch the file.
        with TemporaryDirectory() as d:
            golden = Path(d) / "golden.json"
            store = run_diff.GoldenStore()
            store.record(run_diff.LL, "llvm20", {"gemm": {"0": "a"}})
            store.save(golden)
            blessed = golden.read_text()
            for step in ("--check-golden", "--record-golden"):
                argv = [
                    "run_diff.py",
                    "--python-only",
                    step,
                    "--flavor",
                    "llvm20",
                    "--only",
                    "no_such_family",
                    "--golden-file",
                    str(golden),
                ]
                with self.subTest(step=step):
                    with mock.patch.object(sys, "argv", argv):
                        self.assertEqual(run_diff.main(), 1)
                    self.assertEqual(golden.read_text(), blessed)

    def test_a_golden_record_keeps_the_families_it_excluded(self):
        # --exclude leaves a family to another lane; a record without --only
        # must still re-record only the families it ran, not drop the rest.
        with TemporaryDirectory() as d:
            golden = Path(d) / "golden.json"
            store = run_diff.GoldenStore()
            store.record(
                run_diff.LL, "llvm20", {"kept": {"0": "old"}, "left_out": {"0": "x"}}
            )
            store.save(golden)
            families = [("kept", Path(d)), ("left_out", Path(d))]
            argv = [
                "run_diff.py",
                "--python-only",
                "--record-golden",
                "--flavor",
                "llvm20",
                "--exclude",
                "left_out",
                "--golden-file",
                str(golden),
            ]
            with mock.patch.object(run_diff, "find_families", return_value=families):
                with mock.patch.object(
                    run_diff,
                    "python_reference_families",
                    return_value={"llvm20": ({"kept": {"0": "new"}}, [])},
                ):
                    with mock.patch.object(sys, "argv", argv):
                        with mock.patch.dict(
                            os.environ, {"ROCKE_LLVM_FLAVOR": "llvm24"}
                        ):
                            self.assertEqual(run_diff.main(), 0)
                            self.assertEqual(os.environ["ROCKE_LLVM_FLAVOR"], "llvm24")
            recorded = run_diff.GoldenStore.load(golden).section(run_diff.LL, "llvm20")
            self.assertEqual(recorded, {"kept": {"0": "new"}, "left_out": {"0": "x"}})


class TestLibraryArchiveGuard(unittest.TestCase):
    """A library emitter needs librocke_library.a; without it every library
    family would fail to link and read as COMPILE_FAIL."""

    def drive_main(self, tmp, *extra):
        archive = tmp / "librocke_core.a"
        archive.touch()
        argv = ["run_diff.py", "--archive", str(archive), *extra]
        families = [("libfam", run_diff.LIB_PARITY)]
        with mock.patch.object(run_diff, "find_families", return_value=families):
            with mock.patch.object(
                run_diff, "library_sources_present", return_value=True
            ):
                with mock.patch.object(run_diff, "LIBRARY_ARCHIVE", None):
                    with mock.patch.object(run_diff, "run_family") as run_family:
                        with mock.patch.object(sys, "argv", argv):
                            with self.assertRaises(SystemExit) as raised:
                                run_diff.main()
        run_family.assert_not_called()
        return str(raised.exception.code)

    def test_library_sources_without_an_archive_exit_naming_it(self):
        with TemporaryDirectory() as d:
            message = self.drive_main(Path(d))
        self.assertIn("no librocke_library.a was found", message)

    def test_a_named_library_archive_that_is_missing_exits(self):
        with TemporaryDirectory() as d:
            missing = Path(d) / "nope" / "librocke_library.a"
            message = self.drive_main(Path(d), "--library-archive", str(missing))
        self.assertIn(f"library archive not found: {missing}", message)


class TestConfigEnumeration(unittest.TestCase):
    """Both differential paths must visit the expanded catalog and its end."""

    @classmethod
    def setUpClass(cls):
        import importlib.util

        source = (
            Path(__file__).resolve().parents[1] / "parity" / "gfx1250_lowering_emit.py"
        )
        spec = importlib.util.spec_from_file_location(
            "gfx1250_lowering_configs", source
        )
        emitter = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "path", [str(source.parent), *sys.path]):
            spec.loader.exec_module(emitter)
        cls.emitter = emitter
        cls.config_count = len(emitter.CONFIGS)

    def test_scale_pair_order_matches_explicit_tables(self):
        # Fingerprint captured from the supported explicit tuples before loop generation.
        # The order is observable: both emitters select kernels by case index.
        pairs = self.emitter._SCALE_PAIRS
        self.assertEqual(len(pairs), 18)
        self.assertEqual(len(set(pairs)), 18)
        fingerprint = hashlib.sha256(
            json.dumps(pairs, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(
            fingerprint,
            "170e1ae8da6070187bb0877ee05a9ecc3999fd20e42dc4907e44478833e0b9aa",
        )

    def drive_family(self, driver, mismatch=None):
        def emit(idx, mode, native=False):
            if idx >= self.config_count:
                return 1, b"", "unknown config index"
            prefix = "ir" if mode == "ir" else "ll"
            if native and idx == mismatch:
                prefix = "different"
            return 0, f"{prefix}-{idx}".encode(), ""

        if driver == "builders":
            visited = {"native": [], "python": []}

            def emissions(kind, indices, mode):
                out = []
                for idx in indices:
                    visited[kind].append(idx)
                    rc, text, error = emit(idx, mode, kind == "native")
                    out.append(
                        run_diff.Emission(
                            rc, bool(text), run_diff.sh(text) if text else None, error
                        )
                    )
                    if idx >= self.config_count:
                        break
                return batch(*out)

            with (
                mock.patch.object(
                    run_diff, "compile_c", return_value=(Path("emit"), "")
                ),
                mock.patch.object(
                    run_diff,
                    "_run_native_configs",
                    side_effect=lambda binary, indices, mode, canonical, **kw: emissions(
                        "native", indices, mode
                    ),
                ),
                mock.patch.object(
                    run_diff,
                    "_run_python_batch",
                    side_effect=lambda family, indices, mode, **kw: emissions(
                        "python", indices, mode
                    ),
                ),
            ):
                result = run_diff.run_family("gfx1250_lowering", Path("archive"), "ll")
            self.assertEqual(visited["native"], visited["python"])
            return result["configs"], result["status"], visited["python"]

        def lower(cli, family, ir, ref):
            idx = int(ir.split(b"-")[1])
            out = b"different" if idx == mismatch else ref
            return 0, out, "", "gfx1250"

        with (
            mock.patch.object(
                ir_artifact_diff,
                "run_py",
                side_effect=lambda family, idx, mode: emit(idx, mode),
            ) as py,
            mock.patch.object(ir_artifact_diff, "lower_artifact", side_effect=lower),
        ):
            rows = ir_artifact_diff.run_family(Path("cli"), "gfx1250_lowering")
        indices = [c.args[1] for c in py.call_args_list if c.args[2] == "ll"]
        return rows, ir_artifact_diff.family_status(rows)[0], indices

    def test_supported_catalog_census(self):
        # This is a coverage contract, not a traversal requirement: a deliberate
        # catalog change updates the census separately from the driver behavior.
        self.assertEqual(self.config_count, 116)

    def test_both_drivers_visit_all_configs_and_stop_at_end(self):
        for driver, status in (("builders", "GREEN"), ("artifacts", "IDENTICAL")):
            with self.subTest(driver=driver):
                rows, actual_status, indices = self.drive_family(driver)
                self.assertEqual(len(rows), self.config_count)
                self.assertEqual(indices, list(range(self.config_count + 1)))
                self.assertEqual(actual_status, status)

    def test_new_feature_probes_follow_the_existing_scale_configs(self):
        # The feature probes, then the three TDM descriptor configs appended
        # after them (the builder, and its lowering with a fixed and a runtime
        # row pitch), so no earlier index moved.
        self.assertEqual(
            [build.__name__ for build, arch in self.emitter.CONFIGS[-10:-2]],
            [
                "build_data_prefetch",
                "build_cluster",
                "build_cluster_dims",
                "build_multicast",
                "build_tdm",
                "build_buffer_store_cachepolicy",
                "build_buffer_load_scalar",
                "build_tdm_descriptor",
            ],
        )
        self.assertTrue(
            all(arch == "gfx1250" for _, arch in self.emitter.CONFIGS[-10:])
        )

    def test_both_drivers_detect_drift_beyond_default_cap(self):
        late = run_diff.MAX_CFG
        # The supported catalog is now smaller; retain the future-growth guard.
        with mock.patch.object(self, "config_count", late + 17):
            for driver in ("builders", "artifacts"):
                with self.subTest(driver=driver):
                    rows, status, _ = self.drive_family(driver, mismatch=late)
                    self.assertEqual(status, "DRIFT")
                    self.assertIn(rows[late]["verdict"], ("MISMATCH", "DRIFT"))

    def test_truncated_default_record_batch_is_not_complete_for_scaled_family(self):
        success = run_diff.Emission(0, True, "same", "")
        ended = run_diff.Emission(2, False, None, "unknown config")
        synthetic_count = run_diff.MAX_CFG + 17
        full = batch(*([success] * synthetic_count), ended)
        truncated = batch(*([success] * run_diff.MAX_CFG))
        for native, python in ((full, truncated), (truncated, full)):
            with (
                mock.patch.object(
                    run_diff, "compile_c", return_value=(Path("emit"), "")
                ),
                mock.patch.object(run_diff, "_run_native_configs", return_value=native),
                mock.patch.object(run_diff, "_run_python_batch", return_value=python),
            ):
                result = run_diff.run_family("gfx1250_lowering", Path("archive"), "ll")
            self.assertEqual(result["status"], "BATCH_INCOMPLETE")
            self.assertIn(f"{run_diff.MAX_CFG} records", result["error"])

    def test_default_cap_would_miss_late_drift(self):
        self.assertEqual(run_diff.config_limit("gemm"), 256)
        for driver, status in (("builders", "GREEN"), ("artifacts", "IDENTICAL")):
            with (
                self.subTest(driver=driver),
                mock.patch.object(self, "config_count", run_diff.MAX_CFG + 17),
                mock.patch.object(run_diff, "FAMILY_MAX_CFG", {}),
            ):
                rows, actual_status, _ = self.drive_family(
                    driver, mismatch=run_diff.MAX_CFG
                )
                self.assertEqual(len(rows), run_diff.MAX_CFG)
                self.assertEqual(actual_status, status)


class ExpectedRejectionTest(unittest.TestCase):
    """A config with a pinned rejection passes only for that reason, on both sides."""

    PATTERN = r"fastKV register-P experiment does not support additive bias"
    RIGHT = "ValueError: fastKV register-P experiment does not support additive bias"
    OTHER = "ValueError: use_additive_bias does not support use_transposed_mask_once"
    TYPO = "TypeError: got an unexpected keyword argument 'use_additve_bias'"

    @staticmethod
    def rejected(error):
        return run_diff.Emission(1, False, None, error)

    def check(self, verdict, c_error, p_error):
        return run_diff.check_expected_rejection(
            verdict, self.rejected(c_error), self.rejected(p_error), self.PATTERN
        )

    def test_both_engines_must_give_the_pinned_reason(self):
        self.assertEqual(
            self.check("BOTH_REJECTED", self.RIGHT, self.RIGHT), "BOTH_REJECTED"
        )
        for c_error, p_error in (
            (self.RIGHT, self.OTHER),
            (self.OTHER, self.RIGHT),
            (self.RIGHT, self.TYPO),
        ):
            with self.subTest(c=c_error, p=p_error):
                self.assertEqual(
                    self.check("BOTH_REJECTED", c_error, p_error),
                    "REJECTION_MISMATCH",
                )

    def test_a_pinned_config_that_builds_is_drift(self):
        built = run_diff.Emission(0, True, "abc", "")
        self.assertEqual(
            run_diff.check_expected_rejection("IDENTICAL", built, built, self.PATTERN),
            "REJECTION_MISMATCH",
        )
        self.assertIn("REJECTION_MISMATCH", DRIFT_VERDICTS)

    def test_drift_verdicts_are_kept(self):
        for verdict in ("ASYMMETRIC", "CRASH", "MISMATCH"):
            with self.subTest(verdict=verdict):
                self.assertEqual(self.check(verdict, self.RIGHT, self.RIGHT), verdict)

    def test_a_pinned_config_that_builds_stays_drift_in_canonical_triage(self):
        c_built = run_diff.Emission(
            0, True, run_diff.sh(b"C++ text"), "", canonical_sha="same"
        )
        p_built = run_diff.Emission(
            0, True, run_diff.sh(b"Python text"), "", canonical_sha="same"
        )
        ended = run_diff.Emission(2, False, None, "unknown config")

        def verdict(rejections):
            with (
                mock.patch.object(
                    run_diff, "compile_c", return_value=(Path("emit_c"), "")
                ),
                mock.patch.object(
                    run_diff, "expected_rejections", return_value=rejections
                ),
                mock.patch.object(
                    run_diff, "_run_native_configs", return_value=batch(c_built, ended)
                ),
                mock.patch.object(
                    run_diff, "_run_python_batch", return_value=batch(p_built, ended)
                ),
            ):
                result = run_diff.run_family(
                    "gemm", Path("archive.a"), "ir", canonical=True
                )
            return result["status"], result["configs"][0]["verdict"]

        # Unpinned: the raw hashes differ but the canonical ones match.
        self.assertEqual(verdict({}), ("CANON_ONLY", "CANON_EQUAL"))
        # Pinned: building a config that must be rejected fails the family.
        self.assertEqual(verdict({0: self.PATTERN}), ("DRIFT", "MISMATCH"))

    def test_table_is_read_without_importing_the_emitter(self):
        with TemporaryDirectory() as tmp:
            emitter = Path(tmp) / "fam_emit.py"
            emitter.write_text(
                "import does_not_exist\n_EXPECTED_REJECTIONS = {3: r'boom'}\n"
            )
            self.assertEqual(run_diff.expected_rejections(emitter), {3: "boom"})
            emitter.write_text("_CONFIGS = {}\n")
            self.assertEqual(run_diff.expected_rejections(emitter), {})


if __name__ == "__main__":
    unittest.main()
