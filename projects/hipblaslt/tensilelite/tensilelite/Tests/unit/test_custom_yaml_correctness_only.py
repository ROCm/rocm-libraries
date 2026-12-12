# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Keep the Tests/custom YAMLs correctness tests.

CI runs every config under Tests/custom to build its custom kernels and check their results.
Nothing in CI reads timings or library logic from them, so these configs time nothing and run no
LibraryLogic. ``python -m tensilelite.TuneCustomKernels`` adds both when a kernel is tuned.
"""

from pathlib import Path

import pytest
import yaml

from tensilelite import LibraryIO
from tensilelite.Common.GlobalParameters import defaultGlobalParameters


pytestmark = pytest.mark.unit

_CUSTOM_DIR = Path(__file__).resolve().parents[1] / "custom"


def _config_violations(config):
    """Why one parsed config is not a correctness-only test, one message per reason."""
    global_parameters = config.get("GlobalParameters") or {}
    violations = []

    syncs = global_parameters.get("SyncsPerBenchmark")
    if type(syncs) is not int or syncs != 0:
        violations.append(f"GlobalParameters.SyncsPerBenchmark is {syncs!r}, not 0")

    elements = global_parameters.get(
        "NumElementsToValidate", defaultGlobalParameters["NumElementsToValidate"]
    )
    if elements == 0:
        violations.append("GlobalParameters.NumElementsToValidate is 0, which turns validation off")

    # BenchmarkProblems returns a failed validation to the test only when ExitOnFails is set.
    exit_on_fails = global_parameters.get("ExitOnFails", defaultGlobalParameters["ExitOnFails"])
    if not exit_on_fails:
        violations.append(
            f"GlobalParameters.ExitOnFails is {exit_on_fails!r}, so a failed validation passes"
        )

    for section in ("LibraryLogic", "LibraryClient"):
        if section in config:
            violations.append(f"has a top-level {section} section")
    return violations


def _custom_yaml_violations(custom_dir):
    yaml_paths = sorted(
        path for pattern in ("*.yaml", "*.yml") for path in custom_dir.rglob(pattern)
    )
    assert yaml_paths, f"No custom test YAMLs found in {custom_dir}"

    offenders = []
    for path in yaml_paths:
        config = LibraryIO.readYAML(path)
        # The test harness runs only mappings with BenchmarkProblems.
        if not isinstance(config, dict) or "BenchmarkProblems" not in config:
            continue
        rel_path = path.relative_to(custom_dir).as_posix()
        offenders += [f"{rel_path}: {violation}" for violation in _config_violations(config)]
    return offenders


def test_custom_yaml_files_are_correctness_only():
    offenders = _custom_yaml_violations(_CUSTOM_DIR)
    if offenders:
        pytest.fail(
            "Tests/custom YAMLs build and validate custom kernels. Set "
            "GlobalParameters.SyncsPerBenchmark: 0, keep validation on (neither "
            "NumElementsToValidate nor ExitOnFails 0), and remove LibraryLogic and "
            "LibraryClient. To time the kernels and write library logic, run "
            "python -m tensilelite.TuneCustomKernels (see tensilelite/CustomKernels/README.md).\n"
            + "\n".join(f"  {offender}" for offender in offenders),
            pytrace=False,
        )


_CORRECTNESS_ONLY = {"SyncsPerBenchmark": 0, "NumElementsToValidate": -1}


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param({"GlobalParameters": _CORRECTNESS_ONLY}, [], id="correctness-only"),
        pytest.param(
            {"GlobalParameters": {"SyncsPerBenchmark": 0}}, [], id="default-validation"
        ),
        pytest.param(
            {"GlobalParameters": {"NumElementsToValidate": -1}},
            ["GlobalParameters.SyncsPerBenchmark is None, not 0"],
            id="syncs-omitted",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "SyncsPerBenchmark": 1}},
            ["GlobalParameters.SyncsPerBenchmark is 1, not 0"],
            id="timed",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "SyncsPerBenchmark": False}},
            ["GlobalParameters.SyncsPerBenchmark is False, not 0"],
            id="syncs-bool",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "NumElementsToValidate": 0}},
            ["GlobalParameters.NumElementsToValidate is 0, which turns validation off"],
            id="validation-off",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "ExitOnFails": 0}},
            ["GlobalParameters.ExitOnFails is 0, so a failed validation passes"],
            id="failures-ignored",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "ExitOnFails": False}},
            ["GlobalParameters.ExitOnFails is False, so a failed validation passes"],
            id="failures-ignored-bool",
        ),
        pytest.param(
            {"GlobalParameters": {**_CORRECTNESS_ONLY, "ExitOnFails": 2}},
            [],
            id="exit-during-run",
        ),
        pytest.param(
            {"GlobalParameters": _CORRECTNESS_ONLY, "LibraryLogic": {"ArchitectureName": "gfx950"}},
            ["has a top-level LibraryLogic section"],
            id="library-logic",
        ),
        pytest.param(
            {"GlobalParameters": _CORRECTNESS_ONLY, "LibraryLogic": None, "LibraryClient": None},
            ["has a top-level LibraryLogic section", "has a top-level LibraryClient section"],
            id="empty-logic-and-client",
        ),
        pytest.param(
            {"LibraryLogic": None},
            [
                "GlobalParameters.SyncsPerBenchmark is None, not 0",
                "has a top-level LibraryLogic section",
            ],
            id="no-global-parameters",
        ),
    ],
)
def test_custom_yaml_policy(tmp_path, config, expected):
    yaml_path = tmp_path / "group" / "custom_example.yaml"
    yaml_path.parent.mkdir()
    yaml_path.write_text(yaml.safe_dump({**config, "BenchmarkProblems": []}), encoding="utf-8")

    assert _custom_yaml_violations(tmp_path) == [
        f"group/custom_example.yaml: {violation}" for violation in expected
    ]


def test_custom_yaml_policy_skips_files_the_harness_does_not_run(tmp_path):
    (tmp_path / "logic.yaml").write_text(yaml.safe_dump([{"MinimumRequiredVersion": "5.0.0"}]))
    (tmp_path / "data.yml").write_text(yaml.safe_dump({"LibraryLogic": None}))

    assert _custom_yaml_violations(tmp_path) == []
