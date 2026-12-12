#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build the test matrix for therock-filtered-tests.yml.

TheRock's ``fetch_test_configurations.py`` has already produced the matrix of component
jobs (runner, container, timeout, test script). This script keeps the requested
components and changes each job's ``test_script`` so that it first narrows the
component's CTest entries with ``filter_ctest_gtests.py`` and then runs the original
test script, so the usual runner still executes the tests.

It also checks the requested ops against the bundle directories at the commit that was
dispatched, so a misspelled op fails here and not as a job that ran nothing.

Two steps, selected by the first argument:
  labels   print the ``test:<component>`` labels TheRock's script selects jobs by
  matrix   build the narrowed matrix

Environment (all set by the workflow):
  COMPONENTS         comma-separated component names to run
  COMPONENTS_JSON    (matrix) matrix JSON from fetch_test_configurations.py
  TEST_TYPE          quick | standard | comprehensive | full
  OPS                comma-separated bundle ops (globs allowed), or empty
  GTEST_FILTER       gtest filter used instead of OPS, or empty
  TIER_ONLY          "true" to skip the tiers below TEST_TYPE
  GITHUB_REPOSITORY, GITHUB_SHA, GITHUB_OUTPUT
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import filter_ctest_gtests as filt  # noqa: E402

BUNDLES_PATH = "dnn-providers/integration-tests/integration-test-bundles"
FILTER_SCRIPT = ".github/scripts/filter_ctest_gtests.py"

# Component job name -> its CTest directory under $THEROCK_BIN_DIR. This is the mapping
# of COMPONENT_DIR_MAPPING in TheRock's test_runner.py for the components that run
# bundle suites.
COMPONENT_TEST_DIRS = {
    "hipdnn-integration-tests": "hipdnn_integration_tests_ctest",
    "miopenprovider": "miopen_plugin",
    "hipblasltprovider": "hipblaslt_plugin",
    "hipkernelprovider": "hip_kernel_provider",
}

COMPONENT_NAME_RE = re.compile(r"^[a-z0-9-]+$")

ListDir = Callable[[str, str, str], list[str]]


class MatrixError(Exception):
    """An input problem the workflow should report as one line."""


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def lookup_family(token: str, families: dict) -> str:
    """Match a Multi-Arch family token to a matrix key.

    Accepts the matrix key (``gfx94x``) or the artifact family string
    (``gfx94X-dcgpu``). Comparison is case-insensitive, as in
    TheRock's ``configure_multi_arch_ci.py``.
    """
    key = token.strip().lower()
    if key in families:
        return key
    matches = [
        name
        for name, config in families.items()
        if any(
            isinstance(info, dict) and str(info.get("family", "")).lower() == key
            for info in config.values()
        )
    ]
    if len(matches) == 1:
        return matches[0]
    known = ", ".join(sorted(families))
    raise MatrixError(f"unsupported GPU family {token!r}; known families: {known}")


def resolve_families(requested: str, platform: str, families: dict) -> list[dict]:
    """Resolve one platform's family input into runnable test targets.

    ``all`` expands to every family in ``families`` that has this platform, a
    ``release`` build, and a test runner. ``none`` (or an empty value) selects
    nothing. Any other comma-separated list is matched with ``lookup_family``.
    Families with no runner are skipped, the same way Multi-Arch builds them
    but does not test them. An explicit list that resolves to nothing is an
    error, so a typo cannot schedule an empty run.
    """
    tokens = parse_list(requested)
    lowered = [token.lower() for token in tokens]
    if not tokens or lowered == ["none"]:
        return []
    expand_all = lowered == ["all"]
    names = (
        list(families)
        if expand_all
        else [lookup_family(token, families) for token in tokens]
    )

    resolved: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for name in names:
        info = families[name].get(platform)
        if not isinstance(info, dict):
            if expand_all:
                continue
            print(f"skip {name} on {platform}: no {platform} entry")
            continue
        if "release" not in info.get("build_variants", ["release"]):
            print(f"skip {name} on {platform}: no release build")
            continue
        runner = info.get("test-runs-on") or ""
        if not runner:
            print(f"skip {name} on {platform}: no test runner")
            continue
        artifact = info["family"]
        if (platform, artifact) in seen:
            continue
        seen.add((platform, artifact))
        resolved.append(
            {
                "platform": platform,
                "matrix_key": name,
                "amdgpu_family": artifact,
                "amdgpu_targets": ",".join(info["fetch-gfx-targets"]),
                "test_runs_on": runner,
            }
        )
    if not expand_all and tokens and not resolved:
        raise MatrixError(
            f"{platform}_amdgpu_families={requested!r} matched no family with a "
            f"{platform} test runner"
        )
    return resolved


def validate_components(requested: list[str]) -> list[str]:
    if not requested:
        raise MatrixError("no component requested")
    for name in requested:
        if not COMPONENT_NAME_RE.match(name):
            raise MatrixError(f"invalid component name {name!r}")
        if name not in COMPONENT_TEST_DIRS:
            raise MatrixError(
                f"component {name!r} does not run bundle suites; "
                f"choose from: {', '.join(sorted(COMPONENT_TEST_DIRS))}"
            )
    return requested


def gh_list_dir(repository: str, ref: str, path: str) -> list[str]:
    """Names of the entries of a repository directory at ``ref`` (via the gh CLI)."""
    result = subprocess.run(
        [
            "gh",
            "api",
            f"repos/{repository}/contents/{path}?ref={ref}",
            "--jq",
            ".[].name",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise MatrixError(f"could not list {path} at {ref}: {result.stderr.strip()}")
    return result.stdout.split()


def validate_ops(
    ops: list[str],
    tier: str,
    tier_only: bool,
    repository: str,
    ref: str,
    list_dir: ListDir = gh_list_dir,
) -> None:
    """Fail when an op pattern matches no bundle directory in the selected tiers."""
    available: set[str] = set()
    for tier_name in filt.tiers_up_to(tier, tier_only):
        available.update(list_dir(repository, ref, f"{BUNDLES_PATH}/{tier_name}"))
    for op in ops:
        if not any(filt.glob_matches(op, name) for name in available):
            raise MatrixError(
                f"op {op!r} matches no bundle directory in the "
                f"{', '.join(filt.tiers_up_to(tier, tier_only))} tier(s) at {ref[:12]}. "
                f"Known ops include: {', '.join(sorted(available)[:12])}, ..."
            )


def build_test_script(
    original: str,
    component: str,
    tier: str,
    ops: str,
    gtest_filter: str,
    tier_only: bool,
    repository: str,
    sha: str,
) -> str:
    """Shell program for the component job: fetch the filter script, narrow, then run."""
    url = f"https://raw.githubusercontent.com/{repository}/{sha}/{FILTER_SCRIPT}"
    local = '"${RUNNER_TEMP:-/tmp}/filter_ctest_gtests.py"'
    fetch = (
        "python -c 'import sys, urllib.request; "
        "urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "
        f"{shlex.quote(url)} {local}"
    )
    narrow = [
        "python",
        local,
        "--test-dir",
        f'"$THEROCK_BIN_DIR/{COMPONENT_TEST_DIRS[component]}"',
        "--tier",
        shlex.quote(tier),
    ]
    if gtest_filter:
        narrow += ["--gtest-filter", shlex.quote(gtest_filter)]
    else:
        narrow += ["--ops", shlex.quote(ops)]
    if tier_only:
        narrow.append("--tier-only")
    return " && ".join([fetch, " ".join(narrow), original])


def build_matrix(
    components_json: str,
    requested: list[str],
    tier: str,
    ops: str,
    gtest_filter: str,
    tier_only: bool,
    repository: str,
    sha: str,
) -> list[dict]:
    if bool(ops.strip()) == bool(gtest_filter.strip()):
        raise MatrixError("set exactly one of 'ops' and 'gtest_filter'")
    available = {c["job_name"]: c for c in json.loads(components_json or "[]")}
    matrix = []
    for name in validate_components(requested):
        component = available.get(name)
        if component is None:
            raise MatrixError(
                f"component {name!r} is not in TheRock's test matrix for this family and "
                f"runner (available: {', '.join(sorted(available)) or 'none'}); check the "
                "family, the runner label and the exclude_family settings"
            )
        updated = dict(component)
        updated["test_type"] = tier
        # One shard: the narrowed run is small, and an empty shard would fail.
        updated["total_shards"] = 1
        updated["shard_arr"] = [1]
        updated["test_script"] = build_test_script(
            component["test_script"],
            name,
            tier,
            ops,
            gtest_filter,
            tier_only,
            repository,
            sha,
        )
        matrix.append(updated)
    return matrix


def write_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        print(f"{name}={value}")
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{name}={value}\n")


def run_labels(env: dict[str, str]) -> int:
    requested = validate_components(parse_list(env["COMPONENTS"]))
    write_output("test_labels", ",".join(f"test:{name}" for name in requested))
    return 0


def run_matrix(env: dict[str, str]) -> int:
    tier = env["TEST_TYPE"]
    ops = ",".join(parse_list(env.get("OPS", "")))
    gtest_filter = env.get("GTEST_FILTER", "").strip()
    tier_only = env.get("TIER_ONLY", "false").lower() == "true"
    repository = env["GITHUB_REPOSITORY"]
    sha = env["GITHUB_SHA"]
    # Validate the shapes first; these are the values that reach the shell.
    filt.tiers_up_to(tier, tier_only)
    if gtest_filter and not filt.FILTER_VALUE_RE.match(gtest_filter):
        raise MatrixError(f"invalid gtest filter {gtest_filter!r}")
    if ops:
        filt.wanted_suite_patterns(parse_list(ops), tier, tier_only)
        validate_ops(parse_list(ops), tier, tier_only, repository, sha)
    matrix = build_matrix(
        env["COMPONENTS_JSON"],
        parse_list(env["COMPONENTS"]),
        tier,
        ops,
        gtest_filter,
        tier_only,
        repository,
        sha,
    )
    print(json.dumps(matrix, indent=2))
    write_output("components", json.dumps(matrix))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in ("labels", "matrix"):
        print("usage: filtered_tests_matrix.py labels|matrix", file=sys.stderr)
        return 2
    try:
        if args[0] == "labels":
            return run_labels(dict(os.environ))
        return run_matrix(dict(os.environ))
    except (MatrixError, filt.FilterError) as error:
        print(f"::error::{error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
