# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check the gfx1250 hardware job's gate: which suites run for which event and files."""

import contextlib
import fnmatch
import io
import subprocess
import sys
import tomllib
import unittest
from unittest import mock
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import configure_gfx1250_hw_ci  # noqa: E402
from configure_gfx1250_hw_ci import PATHS, decide  # noqa: E402

RULES = tomllib.loads(PATHS.read_text())
ORG = '["organization: ROCm"]'
PASSED_JOB = "https://github.com/ROCm/repo/actions/runs/1000/job/2000"


def pr_env(**extra):
    env = {"EVENT": "pull_request", "ACTION": "synchronize", "PR": "1", "LABELS": ORG}
    env.update(extra)
    return env


def suites(decision):
    return decision.run_hipblaslt, decision.run_tensilelite


class EventTest(unittest.TestCase):
    def test_schedule_runs_both_suites(self):
        self.assertEqual(suites(decide({"EVENT": "schedule"}, [], RULES)), (True, True))

    def test_dispatch_follows_its_inputs(self):
        env = {
            "EVENT": "workflow_dispatch",
            "RUN_HIPBLASLT": "true",
            "RUN_TENSILELITE": "false",
        }
        self.assertEqual(suites(decide(env, [], RULES)), (True, False))

    def test_dispatch_with_both_suites_off_skips_the_job(self):
        env = {
            "EVENT": "workflow_dispatch",
            "RUN_HIPBLASLT": "false",
            "RUN_TENSILELITE": "false",
        }
        self.assertFalse(decide(env, [], RULES).run)

    def test_dispatch_without_inputs_runs_both_suites(self):
        self.assertEqual(
            suites(decide({"EVENT": "workflow_dispatch"}, [], RULES)), (True, True)
        )


class PullRequestGateTest(unittest.TestCase):
    CHANGE = ["projects/hipblaslt/tensilelite/tensilelite/KernelWriter.py"]

    def test_draft_is_skipped(self):
        self.assertFalse(decide(pr_env(DRAFT="true"), self.CHANGE, RULES).run)

    def test_pr_without_an_org_label_is_skipped(self):
        self.assertFalse(decide(pr_env(LABELS="[]"), self.CHANGE, RULES).run)

    def test_draft_with_run_label_runs(self):
        env = pr_env(DRAFT="true", LABELS='["organization: ROCm", "ci:run-on-draft"]')
        self.assertTrue(decide(env, self.CHANGE, RULES).run)

    def test_run_label_arriving_on_a_draft_runs(self):
        env = pr_env(
            ACTION="labeled",
            LABEL="ci:run-on-draft",
            DRAFT="true",
            LABELS='["organization: ROCm", "ci:run-on-draft"]',
        )
        self.assertTrue(decide(env, self.CHANGE, RULES).run)

    def test_run_label_arriving_on_a_ready_pr_is_skipped(self):
        env = pr_env(
            ACTION="labeled",
            LABEL="ci:run-on-draft",
            LABELS='["organization: ROCm", "ci:run-on-draft"]',
        )
        self.assertFalse(decide(env, self.CHANGE, RULES).run)

    def test_draft_with_run_label_still_needs_the_org_label(self):
        env = pr_env(DRAFT="true", LABELS='["ci:run-on-draft"]')
        self.assertFalse(decide(env, self.CHANGE, RULES).run)

    def test_streamhpc_label_alone_is_skipped(self):
        env = pr_env(LABELS='["organization: streamhpc"]')
        self.assertFalse(decide(env, self.CHANGE, RULES).run)

    def test_unrelated_label_event_is_skipped(self):
        self.assertFalse(
            decide(pr_env(ACTION="labeled", LABEL="ci:skip"), self.CHANGE, RULES).run
        )

    def test_unrelated_label_on_a_labelled_draft_is_skipped(self):
        env = pr_env(
            ACTION="labeled",
            LABEL="documentation",
            DRAFT="true",
            LABELS='["organization: ROCm", "ci:run-on-draft", "documentation"]',
        )
        self.assertFalse(decide(env, self.CHANGE, RULES).run)

    def test_marked_ready_after_hardware_job_passed_on_head_is_skipped(self):
        env = pr_env(
            ACTION="ready_for_review",
            LABELS='["organization: ROCm", "ci:run-on-draft"]',
        )
        self.assertFalse(decide(env, self.CHANGE, RULES, passed_job_url=PASSED_JOB).run)

    def test_labelled_draft_marked_ready_without_a_passed_job_runs(self):
        # For example, its run failed or was cancelled: the ready event runs it again.
        env = pr_env(
            ACTION="ready_for_review",
            LABELS='["organization: ROCm", "ci:run-on-draft"]',
        )
        self.assertTrue(decide(env, self.CHANGE, RULES, passed_job_url=None).run)

    def test_unlabelled_draft_marked_ready_runs(self):
        env = pr_env(ACTION="ready_for_review")
        self.assertTrue(decide(env, self.CHANGE, RULES).run)

    def test_push_runs_even_if_head_was_tested(self):
        # Only the ready event reuses an earlier result; a push or label event decides as before.
        self.assertTrue(
            decide(pr_env(), self.CHANGE, RULES, passed_job_url=PASSED_JOB).run
        )

    def test_org_label_arriving_runs(self):
        env = pr_env(ACTION="labeled", LABEL="organization: ROCm")
        self.assertTrue(decide(env, self.CHANGE, RULES).run)

    def test_unlisted_files_run_both_suites(self):
        self.assertEqual(suites(decide(pr_env(), None, RULES)), (True, True))

    def test_truncated_file_list_runs_both_suites(self):
        env = pr_env(CHANGED_FILES="3500")
        self.assertEqual(suites(decide(env, ["docs/a.md"] * 3000, RULES)), (True, True))


class PathRulesTest(unittest.TestCase):
    def run_for(self, files):
        return suites(decide(pr_env(), files, RULES))

    def test_docs_only_change_skips_the_job(self):
        files = ["projects/hipblaslt/docs/index.rst", "projects/hipblaslt/README.md"]
        self.assertEqual(self.run_for(files), (False, False))

    def test_unrelated_project_skips_the_job(self):
        self.assertEqual(
            self.run_for(["projects/rocblas/library/src/a.cpp"]), (False, False)
        )

    def test_hipblaslt_library_change_skips_tensilelite(self):
        files = ["projects/hipblaslt/library/src/amd_detail/hipblaslt.cpp"]
        self.assertEqual(self.run_for(files), (True, False))

    def test_tensilelite_change_runs_both_suites(self):
        files = ["projects/hipblaslt/tensilelite/tensilelite/KernelWriter.py"]
        self.assertEqual(self.run_for(files), (True, True))

    def test_hostnumerics_change_runs_both_clients(self):
        source = "shared/hostnumerics/src/backends/blocked.cpp"
        self.assertEqual(self.run_for([source]), (True, True))
        self.assertEqual(
            self.run_for(["shared/hostnumerics/README.md"]), (False, False)
        )

    def test_mixed_change_runs_both_suites(self):
        files = [
            "projects/hipblaslt/library/src/amd_detail/hipblaslt.cpp",
            "shared/origami/src/a.cpp",
        ]
        self.assertEqual(self.run_for(files), (True, True))

    def test_python_bindings_only_change_skips_the_job(self):
        files = [
            "projects/hipblaslt/python/src/hipblaslt/_loader.py",
            "projects/hipblaslt/python/csrc/module.cpp",
        ]
        self.assertEqual(self.run_for(files), (False, False))

    def test_python_bindings_with_another_change_still_run(self):
        files = [
            "projects/hipblaslt/python/csrc/module.cpp",
            "projects/hipblaslt/tensilelite/tensilelite/KernelWriter.py",
        ]
        self.assertEqual(self.run_for(files), (True, True))

    def test_a_library_file_moved_into_the_bindings_still_runs(self):
        # The files API reports a rename's old path too, and that one is a library change.
        files = [
            "projects/hipblaslt/python/csrc/hipblaslt.cpp",
            "projects/hipblaslt/library/src/amd_detail/hipblaslt.cpp",
        ]
        self.assertEqual(self.run_for(files), (True, False))

    def test_therock_pin_runs_both_suites(self):
        self.assertEqual(
            self.run_for([".github/actions/ci-env/action.yml"]), (True, True)
        )

    def test_every_run_pattern_matches_a_tracked_file(self):
        # A pattern for a moved or deleted path would silently stop triggering the job.
        # git lists the whole tree even in the gate job's sparse checkout.
        repo_root = Path(__file__).resolve().parents[3]
        tracked = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        for pattern in RULES["run"]:
            self.assertTrue(
                any(fnmatch.fnmatch(path, pattern) for path in tracked),
                f"{pattern} matches no tracked file",
            )


class PassedHardwareJobTest(unittest.TestCase):
    """Which earlier runs on the head commit let the ready event skip the hardware job."""

    def lookup(self, jobs_per_run, runs_fail=False):
        """Run passed_hardware_job against fake `gh api` output. jobs_per_run lists, newest
        run first, each run's hardware job lines ("status\tconclusion\turl").
        """
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            path = next(arg for arg in command if arg.startswith("repos/"))
            if "/workflows/" in path:
                stdout = "".join(f"{1000 + i}\n" for i in range(len(jobs_per_run)))
                returncode = 1 if runs_fail else 0
            else:
                run = int(path.split("/runs/")[1].split("/")[0])
                stdout = "".join(line + "\n" for line in jobs_per_run[run - 1000])
                returncode = 0
            return subprocess.CompletedProcess(command, returncode, stdout, "error")

        # redirect_stdout keeps the gate's ::warning:: lines out of the Gate job's annotations.
        with mock.patch.object(
            configure_gfx1250_hw_ci.subprocess, "run", fake_run
        ), contextlib.redirect_stdout(io.StringIO()):
            url = configure_gfx1250_hw_ci.passed_hardware_job("ROCm/repo", "1234abcd")
        return url, calls

    def test_passed_job_is_returned_and_only_pull_request_runs_are_asked(self):
        url, calls = self.lookup([["completed\tsuccess\t" + PASSED_JOB]])
        self.assertEqual(url, PASSED_JOB)
        runs_call, jobs_call = (" ".join(call) for call in calls)
        self.assertIn("head_sha=1234abcd&event=pull_request", runs_call)
        self.assertIn("jobs?filter=latest", jobs_call)
        self.assertIn('"gfx1250-strict hipBLASLt + TensileLite"', jobs_call)

    def test_job_and_workflow_names_match_the_workflow_file(self):
        # A renamed job or workflow file would make every lookup find nothing, and the
        # ready event would always run the job again.
        workflow = (
            SCRIPTS_DIR.parent / "workflows" / configure_gfx1250_hw_ci.WORKFLOW_FILE
        )
        name = configure_gfx1250_hw_ci.HARDWARE_JOB_NAME
        self.assertIn(f"\n    name: {name}\n", workflow.read_text())

    def test_runs_whose_job_was_skipped_are_passed_over(self):
        url, _ = self.lookup(
            [["completed\tskipped\tx"], ["completed\tsuccess\tpassed"]]
        )
        self.assertEqual(url, "passed")

    def test_a_later_failure_hides_an_earlier_pass(self):
        url, _ = self.lookup(
            [["completed\tfailure\tx"], ["completed\tsuccess\tpassed"]]
        )
        self.assertIsNone(url)

    def test_cancelled_or_running_job_is_not_a_pass(self):
        self.assertIsNone(self.lookup([["completed\tcancelled\tx"]])[0])
        self.assertIsNone(
            self.lookup([["in_progress\t\tx"], ["completed\tsuccess\tp"]])[0]
        )

    def test_no_run_or_an_api_error_is_not_a_pass(self):
        self.assertIsNone(self.lookup([])[0])
        self.assertIsNone(self.lookup([["completed\tsuccess\tp"]], runs_fail=True)[0])


class MainTest(unittest.TestCase):
    """main() looks the head commit up only on a ready event with REPO and HEAD_SHA set."""

    def run_main(self, **env):
        outputs = {}
        environ = {"REPO": "ROCm/repo", **pr_env(LABELS=ORG, **env)}
        with mock.patch.dict(
            configure_gfx1250_hw_ci.os.environ, environ, clear=True
        ), mock.patch.object(
            configure_gfx1250_hw_ci,
            "list_files_from_api",
            return_value=PullRequestGateTest.CHANGE,
        ), mock.patch.object(
            configure_gfx1250_hw_ci, "passed_hardware_job", return_value=PASSED_JOB
        ) as lookup, mock.patch.object(
            configure_gfx1250_hw_ci, "set_github_output", outputs.update
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            configure_gfx1250_hw_ci.main([])
        return outputs["run"], lookup.call_args_list

    def test_ready_event_skips_after_a_pass_on_the_head(self):
        run, calls = self.run_main(ACTION="ready_for_review", HEAD_SHA="1234abcd")
        self.assertEqual((run, calls), ("false", [mock.call("ROCm/repo", "1234abcd")]))

    def test_push_does_not_look_up_the_head(self):
        run, calls = self.run_main(HEAD_SHA="1234abcd")
        self.assertEqual((run, calls), ("true", []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
