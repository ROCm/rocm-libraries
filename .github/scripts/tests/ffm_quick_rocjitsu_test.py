# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import ffm_quick_rocjitsu as sweep  # noqa: E402


SAMPLE = textwrap.dedent(
    """
    add_test(test_hiprand_kernel "../test_hiprand_kernel")
    set_tests_properties("test_hiprand_kernel" PROPERTIES LABELS "quick;ffm-quick;ffm-full")
    add_test(rocblas-test_ffm-quick_suite python3 "../rocblas_rtest.py" -t ctest_ffm-quick)
    set_tests_properties(rocblas-test_ffm-quick_suite PROPERTIES LABELS "ffm-quick" TIMEOUT 7200)
    add_test(test_hip_api_gpus_ffm-quick_suite [[../test_hip_api]] --gtest_filter=Smoke*)
    set_tests_properties(test_hip_api_gpus_ffm-quick_suite PROPERTIES LABELS "ffm-quick;ffm-full" TIMEOUT 7200)
    add_test("bilinear ffm-quick" "../bilinear" -y configs/quick.yaml)
    set_tests_properties("bilinear ffm-quick" PROPERTIES LABELS "ffm-quick" SKIP_REGULAR_EXPRESSION "unsupported host device")
    add_test(excluded "../excluded")
    set_tests_properties("excluded" PROPERTIES LABELS "ffm-quick;ex_gpu_gfx110X")
    add_test(quick_only "../quick_only")
    set_tests_properties("quick_only" PROPERTIES LABELS "quick")
    """
)


def write_ctest(path: Path, labels: list[str], names: list[str] | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    names = names or ["kernel"]
    joined = ";".join(labels)
    body = []
    for name in names:
        body.append(f'add_test({name} "../{name}")')
        body.append(f'set_tests_properties("{name}" PROPERTIES LABELS "{joined}")')
    path.joinpath("CTestTestfile.cmake").write_text(
        "\n".join(body) + "\n", encoding="utf-8"
    )


class ParseInstalledCTestTest(unittest.TestCase):
    def test_selects_ffm_quick_commands(self):
        tests = sweep.parse_ctest_file(SAMPLE)
        selected = [test for test in tests.values() if sweep.selects_ffm_quick(test)]
        names = [test["name"] for test in selected]
        self.assertEqual(
            names,
            [
                "test_hiprand_kernel",
                "rocblas-test_ffm-quick_suite",
                "test_hip_api_gpus_ffm-quick_suite",
                "bilinear ffm-quick",
            ],
        )
        self.assertEqual(
            tests["rocblas-test_ffm-quick_suite"]["command"],
            ["python3", "../rocblas_rtest.py", "-t", "ctest_ffm-quick"],
        )
        self.assertEqual(
            tests["test_hip_api_gpus_ffm-quick_suite"]["command"][:2],
            ["../test_hip_api", "--gtest_filter=Smoke*"],
        )
        self.assertEqual(sweep.timeout_seconds(tests["test_hiprand_kernel"]), 3600)
        self.assertEqual(
            sweep.timeout_seconds(tests["rocblas-test_ffm-quick_suite"]), 3600
        )

    def test_share_ctest_directory_uses_short_component_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(
                root / "share" / "hsa-amd-aqlprofile",
                ["unittests"],
                ["legacy-tests"],
            )
            found = sweep.discover(root, label="^quick$", components=["aqlprofile"])
            self.assertEqual([item["component"] for item in found], ["aqlprofile"])
            self.assertEqual(found[0]["tests"][0]["name"], "legacy-tests")

    def test_named_rocjpeg_uses_quick_sample_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "share" / "rocjpeg" / "samples" / "jpegDecode").mkdir(parents=True)
            (root / "share" / "rocjpeg" / "images").mkdir()
            found = sweep.discover(root, label="^quick$", components=["rocjpeg"])
            self.assertEqual([item["component"] for item in found], ["rocjpeg"])
            self.assertEqual(
                [test["name"] for test in found[0]["tests"]],
                [name for name, _extra in sweep.JPEG_QUICK_CASES],
            )
            self.assertEqual(sweep.discover(root, label="^quick$"), [])

    def test_missing_components_accepts_source_quick_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "share" / "rocdecode" / "samples" / "videoDecodeRaw").mkdir(
                parents=True
            )
            (root / "share" / "rocdecode" / "video").mkdir()
            self.assertEqual(
                sweep.missing_components(root, "^quick$", ["rocdecode", "rocjpeg"]),
                ["rocjpeg"],
            )

    def test_sample_binary_path_is_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "share" / "rocdecode" / "samples" / "videoDecodeRaw").mkdir(
                parents=True
            )
            (root / "share" / "rocdecode" / "video").mkdir()
            found = sweep.discover(root, label="^quick$", components=["rocdecode"])
            self.assertTrue(Path(found[0]["tests"][0]["command"][0]).is_absolute())

    def test_named_aqlprofile_runs_legacy_script_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "share" / "hsa-amd-aqlprofile").mkdir(parents=True)
            script = root / "share" / "hsa-amd-aqlprofile" / "run_tests.sh"
            script.write_text("#!/bin/sh\n", encoding="utf-8")
            found = sweep.discover(root, label="^quick$", components=["aqlprofile"])
            self.assertEqual([item["component"] for item in found], ["aqlprofile"])
            self.assertEqual(found[0]["directory"], root)
            self.assertEqual(found[0]["tests"][0]["command"], [str(script)])

    def test_libexec_ctest_directory_is_found_by_component_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(
                root / "libexec" / "rocprofiler-compute",
                ["quick", "profile"],
                ["test_utils"],
            )
            found = sweep.discover(
                root, label="^quick$", components=["rocprofiler-compute"]
            )
            self.assertEqual(
                [item["component"] for item in found], ["rocprofiler-compute"]
            )
            self.assertEqual(
                found[0]["directory"], root / "libexec" / "rocprofiler-compute"
            )
            self.assertEqual(sweep.missing_components(
                root, "^quick$", ["rocprofiler-compute"]
            ), [])

    def test_named_rocprofiler_sdk_runs_built_ctest_tree_without_spm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "share" / "rocprofiler-sdk" / "tests"
            tests.mkdir(parents=True)
            (tests / "CMakeLists.txt").write_text("project(t)\n", encoding="utf-8")
            found = sweep.discover(
                root, label="^quick$", components=["rocprofiler-sdk"]
            )
            self.assertEqual([item["component"] for item in found], ["rocprofiler-sdk"])
            self.assertEqual(found[0]["directory"], tests)
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[0], "ctest")
            self.assertTrue(Path(command[command.index("--test-dir") + 1]).is_absolute())
            self.assertEqual(command[command.index("-LE") + 1], "spm")

    def test_named_rocprofiler_systems_runs_ctest_with_label_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "share" / "rocprofiler-systems" / "tests"
            # Generated CTest files use CMake variables the line parser cannot
            # evaluate, so the file must not be split into per-test commands.
            write_ctest(tests, ["quick"], ["ainic-settings-present"])
            found = sweep.discover(
                root, label="^quick$", components=["rocprofiler-systems"]
            )
            self.assertEqual(
                [item["component"] for item in found], ["rocprofiler-systems"]
            )
            self.assertEqual(found[0]["directory"], tests)
            self.assertEqual(
                [test["name"] for test in found[0]["tests"]],
                ["rocprofiler-systems-ctest"],
            )
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[0], "ctest")
            self.assertEqual(command[command.index("--test-dir") + 1], str(tests))
            self.assertEqual(command[command.index("-L") + 1], "^quick$")
            self.assertIn("fork.*", command[command.index("--exclude-regex") + 1])
            self.assertIn("mpi", command[command.index("--label-exclude") + 1])
            self.assertNotIn("--parallel", command)

    def test_rocprofiler_systems_label_follows_the_requested_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "share" / "rocprofiler-systems" / "tests"
            write_ctest(tests, ["standard"])
            found = sweep.discover(
                root, label="^standard$", components=["rocprofiler-systems"]
            )
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[command.index("-L") + 1], "^standard$")

    def test_named_hipfile_runs_unit_label_through_ctest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "share" / "hipfile" / "test"
            tests.mkdir(parents=True)
            # The real file only includes a discovery script, so it has no
            # add_test lines for the parser to find.
            (tests / "CTestTestfile.cmake").write_text(
                "include(script/hipfile_discover.cmake)\n", encoding="utf-8"
            )
            found = sweep.discover(root, label="^quick$", components=["hipfile"])
            self.assertEqual([item["component"] for item in found], ["hipfile"])
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[command.index("--test-dir") + 1], str(tests))
            self.assertEqual(command[command.index("-L") + 1], "unit")

    def test_named_amdsmi_runs_quick_gtest_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "share" / "amd_smi" / "tests"
            tests.mkdir(parents=True)
            binary = tests / "amdsmitst"
            binary.write_text("", encoding="utf-8")
            found = sweep.discover(root, label="^quick$", components=["amdsmi"])
            self.assertEqual([item["component"] for item in found], ["amdsmi"])
            self.assertEqual(found[0]["directory"], tests)
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[0], str(binary))
            self.assertIn("AmdSmiDynamicMetricTest.*", command[1])
            self.assertIn("*Unit*", command[1])
            self.assertEqual(sweep.missing_components(root, "^quick$", ["amdsmi"]), [])

    def test_named_rocr_debug_agent_runs_driver_with_try_rocm_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "tests" / "rocm-debug-agent"
            tests.mkdir(parents=True)
            (tests / "test_rocr-debug-agent.py").write_text("", encoding="utf-8")
            found = sweep.discover(
                root, label="^quick$", components=["rocr-debug-agent"]
            )
            self.assertEqual(
                [item["component"] for item in found], ["rocr-debug-agent"]
            )
            self.assertEqual(found[0]["directory"], tests)
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[0], "python3")
            self.assertEqual(command[-1], "--try-rocm-path")

    ROCSHMEM_FUNCTIONAL = textwrap.dedent(
        """
        add_test(put_n2_w1_z1_uuid "env" "ROCSHMEM_SLR_NP=2" "../../../../share/rocshmem/test_wrapper.sh" "put_n2_w1_z1_uuid" "../../../rocshmem_functional_tests" "-a" "2")
        set_tests_properties(put_n2_w1_z1_uuid PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 125 LABELS "functional;quick;smoke" PROCESSORS 2)
        add_test(get_n2_w8_uuid "env" "ROCSHMEM_SLR_NP=2" "../../../../share/rocshmem/test_wrapper.sh" "get_n2_w8_uuid" "../../../rocshmem_functional_tests" "-a" "2")
        set_tests_properties(get_n2_w8_uuid PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 125 LABELS "functional;standard" PROCESSORS 2)
        """
    )

    def _shmem_tree(self, root: Path) -> Path:
        shmem = root / "bin" / "rocshmem"
        functional = shmem / "tests" / "functional"
        functional.mkdir(parents=True)
        # The root only includes the functional subdirectory, as installed.
        (shmem / "CTestTestfile.cmake").write_text(
            'subdirs("tests/functional")\n', encoding="utf-8"
        )
        (functional / "CTestTestfile.cmake").write_text(
            self.ROCSHMEM_FUNCTIONAL, encoding="utf-8"
        )
        return functional

    def test_named_rocshmem_runs_quick_cases_with_skip_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            functional = self._shmem_tree(root)
            found = sweep.discover(root, label="^quick$", components=["rocshmem"])
            self.assertEqual([item["component"] for item in found], ["rocshmem"])
            self.assertEqual(found[0]["directory"], functional)
            tests = found[0]["tests"]
            self.assertEqual([test["name"] for test in tests], ["put_n2_w1_z1_uuid"])
            self.assertEqual(tests[0]["skip_regex"], sweep.ROCSHMEM_SKIP_REGEX)
            self.assertEqual(tests[0]["command"][0], "env")

    def test_rocshmem_full_set_discovery_also_marks_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._shmem_tree(root)
            found = sweep.discover(root, label="^quick$")
            names = {item["component"]: item for item in found}
            self.assertIn("rocshmem/tests/functional", names)
            for test in names["rocshmem/tests/functional"]["tests"]:
                self.assertEqual(test["skip_regex"], sweep.ROCSHMEM_SKIP_REGEX)

    def test_rocshmem_skip_line_is_reported_as_skipped(self):
        # The wrapper prints "Skip: <case> ..." and exits 125. The harness must
        # count that as skipped, not as passed or failed. The line comes after
        # backend-detection output, so it is not the first line.
        self.assertTrue(
            sweep.output_skips(
                "Warning: No backends detected in rocshmem_info\n"
                "Skip: put_n2_w1_z1_uuid (SLR requires 2 GPUs, only 1 available)\n",
                sweep.ROCSHMEM_SKIP_REGEX,
            )
        )
        self.assertTrue(
            sweep.output_skips(
                "Skip: put_n2_w1_z1_uuid (SLR requires 2 GPUs)\n",
                sweep.ROCSHMEM_SKIP_REGEX,
            )
        )

    def test_rocshmem_env_adds_sysdeps_libs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = sweep.component_env(
                root, "rocshmem/tests/functional", {"LD_LIBRARY_PATH": "/opt/x"}
            )
            paths = env["LD_LIBRARY_PATH"].split(":")
            self.assertEqual(
                paths[:2],
                [str(root / "lib"), str(root / "lib" / "rocm_sysdeps" / "lib")],
            )
            self.assertEqual(paths[-1], "/opt/x")
        self.assertFalse(
            sweep.output_skips(
                "Test passed\nNo skip here\n",
                sweep.ROCSHMEM_SKIP_REGEX,
            )
        )

    def test_named_hip_tests_runs_smoke_ctest_with_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catch = root / "share" / "hip" / "catch_tests"
            catch.mkdir(parents=True)
            (catch / "CTestTestfile.cmake").write_text(
                "include(script/Foo-abc_include.cmake)\n", encoding="utf-8"
            )
            found = sweep.discover(root, label="^quick$", components=["hip-tests"])
            self.assertEqual([item["component"] for item in found], ["hip-tests"])
            self.assertEqual(found[0]["directory"], catch)
            command = found[0]["tests"][0]["command"]
            self.assertEqual(command[:2], ["ctest", "--test-dir"])
            self.assertIn("smoke", command)
            self.assertNotIn("^quick$", command)
            self.assertEqual(
                command[command.index("--timeout") + 1],
                str(sweep.HIP_TESTS_TIMEOUT_SECONDS),
            )
            exclude = command[command.index("--exclude-regex") + 1]
            self.assertIn("Unit_NonHost_Printf_loop", exclude)
            self.assertIn("Unit_hip_linker_spirv_input", exclude)

    def test_hip_tests_env_matches_therock_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = sweep.component_env(root, "hip-tests", {"LD_LIBRARY_PATH": "/opt/x"})
            self.assertEqual(env["THEROCK_REQUIRE_HIP_YAML_ENTRIES"], "1")
            self.assertEqual(env["DEBUG_HIP_GRAPH_MIN_OVERLAP"], "0")
            self.assertEqual(env["ROCM_PATH"], str(root))
            self.assertEqual(env["LD_LIBRARY_PATH"], f"{root / 'lib'}:/opt/x")

    def test_named_rccl_runs_perf_binaries_and_skips_unit_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (bin_dir / "all_reduce_perf").write_text("", encoding="utf-8")
            (bin_dir / "rccl-UnitTests").write_text("", encoding="utf-8")
            found = sweep.discover(root, label="^quick$", components=["rccl"])
            self.assertEqual([item["component"] for item in found], ["rccl"])
            names = [test["name"] for test in found[0]["tests"]]
            self.assertEqual(names, ["all_reduce_perf"])
            self.assertNotIn("rccl-UnitTests", names)

    def test_amdsmi_defaults_to_unprivileged_tier_without_overriding(self):
        env = sweep.component_env(Path("/rocm"), "amdsmi", {})
        self.assertEqual(env["AMDSMI_NON_PRIVILEGED"], "1")
        kept = sweep.component_env(
            Path("/rocm"), "amdsmi", {"AMDSMI_NON_PRIVILEGED": "0"}
        )
        self.assertEqual(kept["AMDSMI_NON_PRIVILEGED"], "0")

    def test_rocprofiler_sdk_without_test_sources_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                sweep.missing_components(Path(tmp), "^quick$", ["rocprofiler-sdk"]),
                ["rocprofiler-sdk"],
            )

    def test_profiler_components_get_tool_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lib" / "rocm_sysdeps" / "lib").mkdir(parents=True)
            (root / "lib" / "rocprofiler-systems").mkdir(parents=True)
            base = {"LD_LIBRARY_PATH": "/base"}
            env = sweep.component_env(root, "rocprofiler-systems", base)
            self.assertEqual(env["ROCPROFSYS_INSTALL_DIR"], str(root))
            self.assertEqual(env["OPAL_PREFIX"], str(root))
            self.assertTrue(
                env["LD_LIBRARY_PATH"].startswith(str(root / "lib" / "rocprofiler-systems"))
            )
            self.assertTrue(env["LD_LIBRARY_PATH"].endswith("/base"))
            sdk = sweep.component_env(root, "rocprofiler-sdk", base)
            self.assertEqual(
                sdk["ROCPROFILER_METRICS_PATH"], str(root / "share" / "rocprofiler-sdk")
            )
            self.assertNotIn("ROCPROFSYS_INSTALL_DIR", sdk)
            self.assertEqual(base, {"LD_LIBRARY_PATH": "/base"})

    def test_other_components_keep_plain_environment(self):
        base = {"PATH": "/bin"}
        self.assertIs(sweep.component_env(Path("/rocm"), "hipRAND", base), base)

    def test_rocjitsu_timeout_is_one_hour(self):
        self.assertEqual(sweep.timeout_seconds({"timeout": 300}), 3600)
        self.assertEqual(sweep.timeout_seconds({"timeout": 7200}), 3600)
        self.assertEqual(sweep.timeout_seconds({"timeout": None}), 3600)
        self.assertEqual(sweep.timeout_seconds({}), 3600)

    def test_skip_regex_matches_ctest_output(self):
        regex = sweep.parse_ctest_file(SAMPLE)["bilinear ffm-quick"]["skip_regex"]
        self.assertTrue(sweep.output_skips("unsupported host device\n", regex))
        self.assertFalse(sweep.output_skips("result mismatch\n", regex))

    def test_discover_orders_small_directories_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(root / "bin" / "hipRAND", ["ffm-quick"], ["kernel"])
            write_ctest(root / "bin" / "rocprim", ["ffm-quick"], ["t0", "t1", "t2"])
            found = sweep.discover(root)
            self.assertEqual(
                [item["component"] for item in found], ["hipRAND", "rocprim"]
            )

    def test_discover_all_quick_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(root / "bin" / "hipRAND", ["quick", "standard"], ["api"])
            write_ctest(root / "bin" / "rocBLAS", ["quick"], ["suite"])
            write_ctest(root / "bin" / "ffm_only", ["ffm-quick"], ["ffm"])
            found = sweep.discover(root, label="^quick$")
            self.assertEqual(
                [item["component"] for item in found], ["hipRAND", "rocBLAS"]
            )

    def test_discover_named_component_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(root / "bin" / "hipRAND", ["quick"], ["api"])
            write_ctest(root / "bin" / "rocBLAS", ["quick"], ["suite"])
            write_ctest(root / "bin" / "rocprim", ["quick"], ["t0"])
            found = sweep.discover(
                root, label="^quick$", components=["hipRAND", "rocprim"]
            )
            self.assertEqual(
                [item["component"] for item in found], ["hipRAND", "rocprim"]
            )
            one = sweep.discover(root, label="^quick$", component="rocBLAS")
            self.assertEqual([item["component"] for item in one], ["rocBLAS"])

    def test_missing_components_lists_unknown_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(root / "bin" / "hipRAND", ["quick"], ["api"])
            self.assertEqual(
                sweep.missing_components(root, "^quick$", ["hipRAND", "missing"]),
                ["missing"],
            )

    def test_list_json_stdout_is_only_the_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ctest(root / "bin" / "hipsolver", ["quick"], ["api"])
            captured = StringIO()
            with redirect_stdout(captured):
                code = sweep.main(
                    [
                        "--rocm-root",
                        str(root),
                        "--label",
                        "quick",
                        "--components",
                        "hipsolver",
                        "--list-json",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(captured.getvalue()),
                {"include": [{"component": "hipsolver"}]},
            )

    def test_matrix_payload_lists_components(self):
        groups = [{"component": "hipRAND"}, {"component": "rocBLAS"}]
        self.assertEqual(
            sweep.matrix_payload(groups),
            {"include": [{"component": "hipRAND"}, {"component": "rocBLAS"}]},
        )

    def test_parse_component_names(self):
        self.assertEqual(
            sweep.parse_component_names(" hipRAND, rocBLAS , "),
            ["hipRAND", "rocBLAS"],
        )
        self.assertEqual(sweep.parse_component_names(""), [])

    def test_label_pattern_anchors_bare_names(self):
        pattern = sweep.label_pattern("quick")
        self.assertTrue(pattern.search("quick"))
        self.assertFalse(pattern.search("ffm-quick"))

    def test_rocjitsu_arg_starting_with_dashes_is_attached(self):
        joined = sweep.attach_option_values(
            ["--rocjitsu-arg", "--cpu-thread-budget=1", "--list-only"],
            "--rocjitsu-arg",
        )
        self.assertEqual(
            joined,
            ["--rocjitsu-arg=--cpu-thread-budget=1", "--list-only"],
        )


if __name__ == "__main__":
    unittest.main()
