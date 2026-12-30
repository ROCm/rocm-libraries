# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check component CI path patterns and the selection they produce."""

import fnmatch
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from component_ci import (
    COMPONENTS,
    EXCLUSION_EXCEPTIONS,
    EXCLUSIONS,
    HIPBLASLT_PYTHON_ALL_LANES_PATHS,
    INFRA_PATHS,
    detect_changed_components,
)


class ComponentCIPathsTest(unittest.TestCase):
    def test_every_pattern_matches_a_tracked_file(self):
        repo_root = Path(__file__).resolve().parents[3]
        patterns = {path for group in COMPONENTS.values() for path in group}
        patterns.update(INFRA_PATHS)
        for table in (EXCLUSIONS, EXCLUSION_EXCEPTIONS):
            patterns.update(path for group in table.values() for path in group)
        patterns.update(HIPBLASLT_PYTHON_ALL_LANES_PATHS)

        # Git can list the complete tree even in component CI's sparse checkout.
        tracked = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

        # Same matcher as component_ci.matches_paths, so a pattern that matches
        # nothing here can never trigger, exclude, or except anything.
        unmatched = sorted(
            p for p in patterns if not any(fnmatch.fnmatch(f, p) for f in tracked)
        )
        self.assertEqual(
            unmatched, [], f"Component CI patterns matching no file: {unmatched}"
        )

    def test_workflow_only_change_runs_its_component(self):
        cases = {
            ".github/workflows/component-ci-stinkytofu.yml": "stinkytofu",
            ".github/workflows/component-ci-rocisa.yml": "rocisa",
            ".github/workflows/component-ci-kintsugi.yml": "kintsugi",
        }
        for workflow_path, expected_component in cases.items():
            with self.subTest(workflow_path=workflow_path):
                changed = detect_changed_components({workflow_path})
                selected = {component for component, runs in changed.items() if runs}
                self.assertEqual(selected, {expected_component})


class LogicCorpusSelectionTest(unittest.TestCase):
    # Code outside logic/ that TensileLogic --check-all decides with. A change
    # to one can reject or accept logic for an architecture that no
    # pull-request build targets (ROCM-33914). Mirrors the validators in
    # run_tensile_logic_check.py. test_run_tensile_logic_check.py checks both
    # lists against what logic/ imports, in the logic-corpus lane.
    CHECK_ALL_DEPENDENCIES = [
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Validators/"
        "MatrixInstruction.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Validators/"
        "WorkGroup.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Problem.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Utilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/__init__.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Capabilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/DataType.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/GlobalParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/MatrixInstructionNaming.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Parallel.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Types.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Utilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/Toolchain/Validators.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels/RuntimeGroup_Cijk_"
        "Alik_Bljk_I4B_BBS_BH_SABBGU8_UserArgs_MT128x128x64_MI16x16x1_SK_gfx1151.s",
        "projects/hipblaslt/tensilelite/tensilelite/LibraryIO.py",
        "projects/hipblaslt/tensilelite/tensilelite/resources.py",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/hardware_caps.hpp",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/instruction/mfma.hpp",
    ]

    def test_check_all_dependency_runs_logic_corpus(self):
        for path in self.CHECK_ALL_DEPENDENCIES:
            with self.subTest(path=path):
                changed = detect_changed_components({path})
                self.assertTrue(changed["hipblaslt_logic_corpus"])

    def test_other_tensilelite_code_skips_logic_corpus(self):
        path = "projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py"
        changed = detect_changed_components({path})
        self.assertFalse(changed["hipblaslt_logic_corpus"])
        self.assertTrue(changed["tensilelite_coverage"])


class KintsugiSelectionTest(unittest.TestCase):
    def test_either_half_runs_kintsugi(self):
        for path in (
            "projects/hipblaslt/utilities/kintsugi/cli.py",
            "projects/hipblaslt/tensilelite/tensilelite/Kintsugi/planner.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(detect_changed_components({path})["kintsugi"])

    def test_generator_source_runs_kintsugi(self):
        # The planner runs the generator, which loads these or is built from them.
        for path in (
            "projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py",
            "projects/hipblaslt/tensilelite/tensilelite/Common/GlobalParameters.py",
            "projects/hipblaslt/tensilelite/rocisa/rocisa/include/hardware_caps.hpp",
            "projects/hipblaslt/tensilelite/rocisa/CMakeLists.txt",
        ):
            with self.subTest(path=path):
                self.assertTrue(detect_changed_components({path})["kintsugi"])

    def test_every_source_the_fingerprint_hashes_runs_kintsugi(self):
        # generator_fingerprint() in Kintsugi/space/catalog.py hashes
        # TensileLite's Python sources outside Kintsugi and Tests.
        root = "projects/hipblaslt/tensilelite/tensilelite/"
        tracked = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        hashed = [
            f
            for f in tracked
            if f.startswith(root)
            and f.endswith(".py")
            and f[len(root) :].split("/")[0] not in ("Kintsugi", "Tests")
        ]
        self.assertTrue(hashed)
        missed = [f for f in hashed if not detect_changed_components({f})["kintsugi"]]
        self.assertEqual(missed, [])

    def test_host_library_header_or_source_runs_kintsugi(self):
        host = "projects/hipblaslt/tensilelite/"
        for name in (
            "include/Tensile/ContractionTaskPredicates.hpp",
            "include/Tensile/PredictionLibrary.hpp",
            "include/Tensile/CachingLibrary.hpp",
            "include/Tensile/Serialization/ContractionSolution.hpp",
            "src/ContractionProblem.cpp",
            "src/ContractionSolution.cpp",
            "src/Debug.cpp",
            "src/msgpack/SolutionState.cpp",
        ):
            with self.subTest(name=name):
                self.assertTrue(detect_changed_components({host + name})["kintsugi"])

    def test_tensilelite_tests_and_docs_skip_kintsugi(self):
        for path in (
            "projects/hipblaslt/tensilelite/tensilelite/Tests/unit/"
            "test_solution_uid_uniqueness.py",
            "projects/hipblaslt/tensilelite/README.md",
            "projects/hipblaslt/tensilelite/TESTING.md",
            "projects/hipblaslt/tensilelite/rocisa/README.md",
        ):
            with self.subTest(path=path):
                self.assertFalse(detect_changed_components({path})["kintsugi"])

    def test_origami_and_the_sources_kintsugi_parses_run_kintsugi(self):
        # Kintsugi runs Origami, and parses these client and library files.
        # Its test_conditions.py checks every file that it parses.
        for path in (
            "shared/origami/src/origami/gemm.cpp",
            "shared/origami/edit_delta/edit_delta.cpp",
            "bindings/python/rocm-origami/pyproject.toml",
            "projects/hipblaslt/clients/bench/src/client.cpp",
            "projects/hipblaslt/clients/bench/include/program_options.hpp",
            "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
        ):
            with self.subTest(path=path):
                self.assertTrue(detect_changed_components({path})["kintsugi"])

    def test_other_trees_the_suites_read_skip_kintsugi(self):
        for path in (
            "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/"
            "asm_full/gfx1201/Equality/gfx1201_Cijk_Ailk_Bjlk_D_B_UserArgs.yaml",
            "projects/hipblaslt/clients/common/src/hipblaslt_bench_options.cpp",
            "projects/hipblaslt/library/src/amd_detail/hipblaslt.cpp",
        ):
            with self.subTest(path=path):
                self.assertFalse(detect_changed_components({path})["kintsugi"])

    def test_generator_source_with_a_tensilelite_test_runs_kintsugi(self):
        changed = {
            "projects/hipblaslt/tensilelite/tensilelite/Activation.py",
            "projects/hipblaslt/tensilelite/tensilelite/Tests/unit/"
            "test_solution_uid_uniqueness.py",
        }
        self.assertTrue(detect_changed_components(changed)["kintsugi"])

    def test_tensilelite_test_exclusion_keeps_the_planner_suite(self):
        path = (
            "projects/hipblaslt/tensilelite/tensilelite/Kintsugi/tests/"
            "test_space_oracle.py"
        )
        self.assertTrue(detect_changed_components({path})["kintsugi"])


class MiopenProseSelectionTest(unittest.TestCase):
    DOCS = {
        "projects/miopen/README.md",
        "projects/miopen/CHANGELOG.md",
        "projects/miopen/docs/index.rst",
        "projects/miopen/docs/how-to/install.rst",
    }

    def test_docs_only_change_skips_miopen(self):
        self.assertFalse(detect_changed_components(self.DOCS)["miopen"])

    def test_docs_with_other_component_code_skips_miopen(self):
        changed = detect_changed_components(self.DOCS | {"shared/stinkytofu/a.cpp"})
        self.assertFalse(changed["miopen"])
        self.assertTrue(changed["stinkytofu"])

    def test_docs_with_miopen_source_runs_miopen(self):
        changed = self.DOCS | {"projects/miopen/src/convolution.cpp"}
        self.assertTrue(detect_changed_components(changed)["miopen"])

    def test_jit_library_source_runs_jit(self):
        changed = {
            "projects/hipblaslt/library/src/amd_detail/hipblaslt-jit-library.cpp"
        }
        selected = detect_changed_components(changed)
        self.assertTrue(selected["hipblaslt_jit"])
        self.assertFalse(selected["geko"])

    def test_unrelated_file_skips_jit(self):
        changed = {"projects/hipblaslt/utilities/geko/pyproject.toml"}
        selected = detect_changed_components(changed)
        self.assertFalse(selected["hipblaslt_jit"])
        self.assertTrue(selected["geko"])

    def test_package_license_runs_miopen(self):
        changed = {"projects/miopen/LICENSE.md"}
        self.assertTrue(detect_changed_components(changed)["miopen"])

    def test_infra_change_runs_miopen_despite_docs_only_component_change(self):
        changed = self.DOCS | {".github/scripts/component_ci.py"}
        self.assertTrue(all(detect_changed_components(changed).values()))

    def test_exclusions_do_not_apply_to_other_components(self):
        changed = {"projects/hipblaslt/tensilelite/README.md"}
        self.assertTrue(detect_changed_components(changed)["tensilelite_coverage"])

    def test_source_renamed_into_docs_runs_miopen(self):
        env = clean_env()
        with tempfile.TemporaryDirectory() as repo:
            source = Path(repo, "projects/miopen/src/sample.cpp")
            source.parent.mkdir(parents=True)
            source.write_text("int sample() { return 1; }\n" * 20)
            git(repo, env, "init", "-q")
            git(repo, env, "add", "-A")
            git(repo, env, "commit", "-qm", "base")
            Path(repo, "projects/miopen/docs").mkdir()
            git(
                repo,
                env,
                "mv",
                "projects/miopen/src/sample.cpp",
                "projects/miopen/docs/sample.md",
            )
            git(repo, env, "commit", "-qm", "move")

            env["BASE_REF"] = "HEAD^"
            outputs = run_component_ci(repo, env)
        self.assertEqual(outputs["miopen"], "true")


class DiffBaseTest(unittest.TestCase):
    """What a push or pull request is diffed against.

    The checkout is a depth-2, blob-less clone, as actions/checkout makes it
    for Configure CI. A local upstream stands in for GitHub. Its last push
    landed two commits, and only the first touched MIOpen.
    """

    def setUp(self):
        self.env = clean_env()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        upstream = Path(tmp.name, "upstream")
        for name in ("projects/miopen/src/a.cpp", "shared/stinkytofu/a.cpp"):
            Path(upstream, name).parent.mkdir(parents=True)
            Path(upstream, name).write_text("base\n")
        git(upstream, self.env, "init", "-q")
        # GitHub serves any reachable commit by SHA, and blob-less clones.
        git(upstream, self.env, "config", "uploadpack.allowAnySHA1InWant", "true")
        git(upstream, self.env, "config", "uploadpack.allowFilter", "true")
        git(upstream, self.env, "add", "-A")
        git(upstream, self.env, "commit", "-qm", "base")
        self.before = git(upstream, self.env, "rev-parse", "HEAD")
        for name in ("projects/miopen/src/a.cpp", "shared/stinkytofu/a.cpp"):
            Path(upstream, name).write_text("changed\n")
            git(upstream, self.env, "commit", "-qam", f"change {name}")

        self.checkout = Path(tmp.name, "checkout")
        git(
            tmp.name,
            self.env,
            "clone",
            "-q",
            "--depth=2",
            "--filter=blob:none",
            upstream.as_uri(),
            str(self.checkout),
        )
        self.head_parent = git(self.checkout, self.env, "rev-parse", "HEAD^")

    def run_event(self, event: str, **env: str) -> dict[str, str]:
        return run_component_ci(
            self.checkout, {**self.env, "GITHUB_EVENT_NAME": event, **env}
        )

    def assert_runs_everything(self, outputs: dict[str, str]):
        self.assertEqual(
            {key: outputs[key] for key in COMPONENTS},
            dict.fromkeys(COMPONENTS, "true"),
        )
        self.assertEqual(outputs["diff_base"], "")

    def test_push_sees_every_commit_it_landed(self):
        outputs = self.run_event("push", PUSH_BEFORE=self.before, PUSH_FORCED="false")
        self.assertEqual(outputs["miopen"], "true")
        self.assertEqual(outputs["stinkytofu"], "true")
        self.assertEqual(outputs["geko"], "false")
        self.assertEqual(outputs["diff_base"], self.before)

    def test_pull_request_diffs_against_head_parent(self):
        # A pull request's HEAD is the merge commit, so HEAD^ is the base tip.
        outputs = self.run_event("pull_request", PUSH_BEFORE=self.before)
        self.assertEqual(outputs["miopen"], "false")
        self.assertEqual(outputs["stinkytofu"], "true")
        self.assertEqual(outputs["diff_base"], self.head_parent)

    def test_new_branch_runs_everything(self):
        outputs = self.run_event("push", PUSH_BEFORE="0" * 40, PUSH_FORCED="false")
        self.assert_runs_everything(outputs)

    def test_force_push_runs_everything(self):
        outputs = self.run_event("push", PUSH_BEFORE=self.before, PUSH_FORCED="true")
        self.assert_runs_everything(outputs)

    def test_unusable_before_runs_everything(self):
        for before in ("", "1" * 40, "--not-a-sha"):
            with self.subTest(before=before):
                outputs = self.run_event(
                    "push", PUSH_BEFORE=before, PUSH_FORCED="false"
                )
                self.assert_runs_everything(outputs)

    def test_manual_run_runs_everything(self):
        self.assert_runs_everything(self.run_event("workflow_dispatch"))

    def test_branch_deletion_selects_nothing(self):
        # GitHub checks out the default branch for a deletion, so a diff
        # against the deleted tip would describe some other change.
        outputs = self.run_event(
            "push", PUSH_BEFORE=self.before, PUSH_FORCED="false", PUSH_DELETED="true"
        )
        self.assertEqual(
            {key: outputs[key] for key in COMPONENTS},
            dict.fromkeys(COMPONENTS, "false"),
        )
        self.assertEqual(outputs["diff_base"], "")

    def test_local_base_needs_no_fetch(self):
        git(self.checkout, self.env, "remote", "set-url", "origin", "/nonexistent")
        outputs = self.run_event(
            "push", PUSH_BEFORE=self.head_parent, PUSH_FORCED="false"
        )
        self.assertEqual(outputs["miopen"], "false")
        self.assertEqual(outputs["stinkytofu"], "true")
        self.assertEqual(outputs["diff_base"], self.head_parent)
        listing, stdout = self.list_changed_files(self.head_parent)
        self.assertEqual(listing.read_text().splitlines(), ["shared/stinkytofu/a.cpp"])
        self.assertNotIn("::warning::", stdout)

    def list_changed_files(self, diff_base: str) -> tuple[Path, str]:
        """Runs the logic-corpus lane's listing; returns its file and stdout."""
        listing = self.checkout.parent / "changed_files.txt"
        stdout = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "component_ci.py"),
                f"--diff-base={diff_base}",
                "--changed-files",
                str(listing),
            ],
            cwd=self.checkout,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return listing, stdout

    def test_changed_files_lists_every_commit_since_base(self):
        listing, _ = self.list_changed_files(self.before)
        self.assertEqual(
            listing.read_text().splitlines(),
            ["projects/miopen/src/a.cpp", "shared/stinkytofu/a.cpp"],
        )

    def test_changed_files_unfetchable_base_writes_nothing(self):
        # No list means the lane checks the whole corpus.
        for diff_base in ("1" * 40, "--not-a-sha"):
            with self.subTest(diff_base=diff_base):
                listing, stdout = self.list_changed_files(diff_base)
                self.assertFalse(listing.exists())
                self.assertIn("::warning::", stdout)

    def test_lanes_do_not_diff_head_parent_themselves(self):
        # A lane that diffs HEAD^ itself sees only a push's last commit. Lanes
        # that scope their checks take Configure CI's diff_base instead.
        workflows = sorted(
            SCRIPTS_DIR.parent.joinpath("workflows").glob("component-ci*.yml")
        )
        self.assertIn(
            "component-ci-logic-corpus.yml", [path.name for path in workflows]
        )
        offenders = [
            path.name
            for path in workflows
            if re.search(r"git diff[^\n]*HEAD\^", path.read_text())
        ]
        self.assertEqual(offenders, [])


def clean_env() -> dict[str, str]:
    """The environment minus git and GitHub Actions state the CI job sets."""
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "GITHUB_"))
        and k not in ("BASE_REF", "PUSH_BEFORE", "PUSH_FORCED", "PUSH_DELETED")
    }


def git(cwd: str | Path, env: dict[str, str], *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=ci",
            "-c",
            "user.email=ci@ci",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def run_component_ci(cwd: str | Path, env: dict[str, str]) -> dict[str, str]:
    """Runs component_ci.py and returns the outputs it would set."""
    lines = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "component_ci.py")],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return dict(
        line.split("=", 1)
        for line in lines
        if line.partition("=")[0].isidentifier() and "=" in line
    )


class TensileLiteLaneSelectionTest(unittest.TestCase):
    """Which changes start the two CPU-only TensileLite lanes."""

    def selected(self, path):
        return detect_changed_components({path})

    def test_tensilelite_source_runs_both_lanes(self):
        result = self.selected(
            "projects/hipblaslt/tensilelite/tensilelite/Activation.py"
        )
        self.assertTrue(result["tensilelite_unit"])
        self.assertTrue(result["tensilelite_gtest"])

    def test_build_inputs_outside_tensilelite_run_the_gtest_lane(self):
        # The gtest build configures through projects/hipblaslt and compiles
        # clients/common sources; each of these files is read by that build.
        for path in (
            "projects/hipblaslt/CMakeLists.txt",
            "projects/hipblaslt/library/experimental/features.cmake",
            "projects/hipblaslt/clients/common/src/hipblaslt_bench_options.cpp",
            "projects/hipblaslt/library/include/hipblaslt/hipblaslt.h",
        ):
            with self.subTest(path=path):
                result = self.selected(path)
                self.assertTrue(result["tensilelite_gtest"])
                self.assertFalse(result["tensilelite_unit"])

    def test_each_lane_runs_when_its_own_workflow_changes(self):
        unit = self.selected(".github/workflows/component-ci-tensilelite-unit.yml")
        gtest = self.selected(".github/workflows/component-ci-tensilelite-gtest.yml")
        self.assertTrue(unit["tensilelite_unit"])
        self.assertFalse(unit["tensilelite_gtest"])
        self.assertTrue(gtest["tensilelite_gtest"])
        self.assertFalse(gtest["tensilelite_unit"])

    def test_hipblaslt_library_source_runs_neither_lane(self):
        result = self.selected(
            "projects/hipblaslt/library/src/amd_detail/hipblaslt.cpp"
        )
        self.assertFalse(result["tensilelite_unit"])
        self.assertFalse(result["tensilelite_gtest"])


if __name__ == "__main__":
    unittest.main()
