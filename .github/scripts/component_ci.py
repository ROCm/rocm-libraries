"""
Determines which component CI jobs to run based on changed files.

Outputs boolean flags per component via GITHUB_OUTPUT:
  - stinkytofu=true/false
  - rocisa=true/false
  - geko=true/false
  - kintsugi=true/false
  - miopen=true/false
  - tensilelite_coverage=true/false
  - tensilelite_unit=true/false
  - tensilelite_gtest=true/false
  - hipblaslt_logic_corpus=true/false
  - hipblaslt_rocjitsu_scripts=true/false
  - hipblaslt_jit=true/false
  - hipblaslt_python=true/false
  - hipblaslt_python_all_lanes=true/false
  - diff_base=<sha>, the commit the changes were diffed against, or empty when
    there was no diff: every component runs, or none does for a branch
    deletion

Each component defines a set of path patterns. If any changed file matches,
that component is marked as triggered. A component may also list exclusions:
changed files that match one (and none of its exceptions) are ignored for that
component only.

Usage:
  python component_ci.py
  python component_ci.py --diff-base <sha> --changed-files <path>
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

from ci_utils import get_modified_paths, matches_paths, set_github_output

COMMIT_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")

COMPONENTS = {
    "stinkytofu": [
        "shared/stinkytofu/**",
        ".github/workflows/component-ci-stinkytofu.yml",
        ".github/actions/setup-rocm-linux/**",
        ".github/actions/setup-rocm-windows/**",
        ".github/actions/pip-install-test/**",
    ],
    "rocisa": [
        "projects/hipblaslt/tensilelite/rocisa/**",
        "shared/stinkytofu/**",
        ".github/workflows/component-ci-rocisa.yml",
        ".github/actions/setup-rocm-linux/**",
        ".github/actions/setup-rocm-windows/**",
        ".github/actions/pip-install-test/**",
    ],
    "geko": [
        "projects/hipblaslt/utilities/geko/**",
        ".github/workflows/component-ci-geko.yml",
        ".github/actions/setup-rocm-linux/**",
        ".github/actions/setup-rocm-windows/**",
        ".github/actions/pip-install-test/**",
    ],
    # Both Kintsugi suites, on CPUs. The planner runs TensileLite's generator,
    # and part of its suite compares stored results with what the generator
    # answers, so the generator's Python sources and the rocisa package
    # select the lane. So do the headers and sources of TensileLite's host
    # library, which the suites read, Origami, which Kintsugi runs, and the
    # client and library sources that Kintsugi parses. The suites also read
    # the shipped logic and other client and library sources, and a change
    # confined to those does not select it.
    "kintsugi": [
        "projects/hipblaslt/utilities/kintsugi/**",
        "projects/hipblaslt/tensilelite/tensilelite/Kintsugi/**",
        # The files that generator_fingerprint() in Kintsugi/space/catalog.py
        # hashes, with the Tests/ exclusion below. fnmatch's * crosses "/".
        "projects/hipblaslt/tensilelite/tensilelite/*.py",
        # The rocisa package that the generator imports, and its build files.
        "projects/hipblaslt/tensilelite/rocisa/rocisa/**",
        "projects/hipblaslt/tensilelite/rocisa/CMakeLists.txt",
        "projects/hipblaslt/tensilelite/rocisa/pyproject.toml",
        # The host library, whose headers and sources the suites read.
        "projects/hipblaslt/tensilelite/include/Tensile/**",
        "projects/hipblaslt/tensilelite/src/**",
        # Origami, whose Python package the planner imports and whose
        # edit_delta scorer the advisor runs. The lane builds both.
        "shared/origami/**",
        "bindings/python/rocm-origami/**",
        # The hipBLASLt files that Kintsugi parses and the patterns above miss,
        # as SOURCES and HOST_SOURCE in advisor/zeroshot/conditions.py and
        # SOURCES in advisor/zeroshot/mx.py name them. Kintsugi's
        # test_conditions.py checks that each of those selects the lane.
        "projects/hipblaslt/clients/bench/include/program_options.hpp",
        "projects/hipblaslt/clients/bench/src/client.cpp",
        "projects/hipblaslt/clients/common/include/hipblaslt_datatype2string.hpp",
        "projects/hipblaslt/clients/common/include/testing_matmul.hpp",
        "projects/hipblaslt/clients/common/src/hipblaslt_arguments.cpp",
        "projects/hipblaslt/library/include/hipblaslt/hipblaslt.h",
        "projects/hipblaslt/library/src/amd_detail/include/hipblaslt_type_strings.hpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/handle.cpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/"
        "rocblaslt_auxiliary.cpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/include/"
        "mx_scale_format.hpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/include/"
        "mx_scale_setup.hpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/include/"
        "rocblaslt_mat_utils.hpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/include/"
        "tensile_type_map.hpp",
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/include/utility.hpp",
        ".github/workflows/component-ci-kintsugi.yml",
        ".github/actions/setup-rocm-linux/**",
    ],
    "miopen": [
        "projects/miopen/**",
        # The hipDNN MIOpen provider carries a copy of MIOpen's rename list,
        # generated from miopen.h, and hand-written declarations of a few
        # MIOpen entry points. MIOpen CI checks both against MIOpen, so a PR
        # touching them has to trigger this component. List only the provider
        # files those checks read (generate_wrapper_sources.py and
        # check_public_abi.py in projects/miopen/script); add any new one.
        "dnn-providers/miopen-provider/MiopenApi.hpp",
        "dnn-providers/miopen-provider/MiopenApiPrivateRename.hpp",
        "dnn-providers/miopen-provider/.clang-format",
        ".github/workflows/component-ci-miopen.yml",
    ],
    "tensilelite_coverage": [
        "projects/hipblaslt/tensilelite/**",
        ".github/workflows/component-ci-tensilelite-coverage.yml",
        ".github/actions/setup-rocm-linux/**",
    ],
    "tensilelite_unit": [
        "projects/hipblaslt/tensilelite/**",
        # rocisa, which the unit tests build, includes these.
        "shared/origami/**",
        "shared/stinkytofu/**",
        "cmake/**",
        ".github/workflows/component-ci-tensilelite-unit.yml",
    ],
    "tensilelite_gtest": [
        "projects/hipblaslt/tensilelite/**",
        # Built into tensilelite-tests (see the workflow's sparse checkout).
        "shared/origami/**",
        "shared/rocroller/**",
        "shared/mxdatagenerator/**",
        "shared/stinkytofu/**",
        "cmake/**",
        # The lane configures through projects/hipblaslt (--preset tensilelite -S ../), and
        # tensilelite-tests compiles clients/common sources and includes hipBLASLt's headers.
        # check_component_inputs.py fails the lane if its build reads a file not covered here.
        "projects/hipblaslt/CMakeLists.txt",
        "projects/hipblaslt/CMakePresets.json",
        "projects/hipblaslt/cmake/**",
        "projects/hipblaslt/clients/common/**",
        "projects/hipblaslt/library/include/**",
        # CMakeLists.txt includes library/experimental/features.cmake at configure time.
        "projects/hipblaslt/library/experimental/**",
        ".github/scripts/check_component_inputs.py",
        ".github/workflows/component-ci-tensilelite-gtest.yml",
    ],
    # The logic corpus is tuning data outside tensilelite/, so a change to it
    # alone triggers no TensileLite lane. This one validates the whole corpus
    # and runs the unit tests that read it; the validator, the code it
    # validates with, the tests' corpus plumbing, and the SolutionUID codec
    # that the uniqueness test reads trigger it too.
    "hipblaslt_logic_corpus": [
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/**",
        "projects/hipblaslt/scripts/run_tensile_logic_check.py",
        "projects/hipblaslt/tensilelite/tensilelite/logic/**",
        "projects/hipblaslt/tensilelite/tensilelite/CustomYamlLoader.py",
        # What --check-all decides with outside logic/: every module logic/
        # and the two validators it calls import. Keep in step with the
        # validators in run_tensile_logic_check.py, which check the whole
        # corpus when one of these changes; test_run_tensile_logic_check.py
        # checks both lists against those imports. The lane's daily run on
        # develop covers what those modules import in turn.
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
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels/**",
        "projects/hipblaslt/tensilelite/tensilelite/LibraryIO.py",
        "projects/hipblaslt/tensilelite/tensilelite/WmmaHighPrecisionVariants.py",
        "projects/hipblaslt/tensilelite/tensilelite/resources.py",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/hardware_caps.hpp",
        # matrixInstructionMnemonic() spells the mnemonic the matrix-instruction
        # validator checks through rocisa's MFMA instruction classes.
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/instruction/mfma.hpp",
        "projects/hipblaslt/tensilelite/tensilelite/Tests/unit/logic_corpus.py",
        "projects/hipblaslt/tensilelite/tensilelite/Tests/unit/"
        "test_solution_uid_uniqueness.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionIdGen.py",
        "projects/hipblaslt/tensilelite/tox.ini",
        ".github/workflows/component-ci-logic-corpus.yml",
        ".github/actions/setup-rocm-linux/**",
    ],
    "hipblaslt_rocjitsu_scripts": [
        "projects/hipblaslt/clients/scripts/rocjitsu/**",
        ".github/scripts/run_rocjitsu_hipblaslt_gemm_race_checks.sh",
        ".github/workflows/component-ci-hipblaslt-rocjitsu-scripts.yml",
    ],
    # GPU build and tests of the JIT library. The workflow itself selects the
    # gfx942 and gfx950 runners.
    "hipblaslt_jit": [
        "projects/hipblaslt/library/src/amd_detail/hipblaslt-jit-*",
        "projects/hipblaslt/CMakeLists.txt",
        "projects/hipblaslt/library/src/amd_detail/CMakeLists.txt",
        "projects/hipblaslt/clients/tests/jit/**",
        "projects/hipblaslt/scripts/jit/**",
        "projects/hipblaslt/tensilelite/include/Tensile/AMDGPUPredicates.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/CachingLibrary.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/ExactLogicLibrary.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/LocalKernelIndex.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/Tensile.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/ContractionProblem.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/ContractionSolution.hpp",
        "projects/hipblaslt/tensilelite/include/Tensile/Serialization/**",
        "projects/hipblaslt/tensilelite/include/Tensile/msgpack/**",
        "projects/hipblaslt/tensilelite/src/ContractionProblem.cpp",
        "projects/hipblaslt/tensilelite/src/ContractionSolution.cpp",
        "projects/hipblaslt/tensilelite/src/msgpack/**",
        "projects/hipblaslt/tensilelite/tensilelite/Common/GlobalParameters.py",
        ".github/workflows/component-ci-hipblaslt-jit.yml",
    ],
    # The opt-in Python bindings. The status test reads hipblas-common.h from
    # the checkout, so a new status is checked on the PR that adds it.
    "hipblaslt_python": [
        "projects/hipblaslt/python/**",
        "projects/hipblaslt/library/include/hipblaslt/**",
        "projects/hipblas-common/library/include/**",
        ".github/workflows/component-ci-hipblaslt-python.yml",
        ".github/scripts/hipblaslt_python_lanes.py",
    ],
}

# Matching files that a component's CI does not depend on, such as prose. A
# change confined to these files does not trigger the component; any other
# matching change still does.
# fnmatch's * crosses "/", so "projects/miopen/*.md" covers nested files.
EXCLUSIONS = {
    # TensileLite's own tests, which the generator does not load.
    "kintsugi": [
        "projects/hipblaslt/tensilelite/tensilelite/Tests/**",
    ],
    "miopen": [
        "projects/miopen/*.md",
        "projects/miopen/*.rst",
    ],
}

# Files matching an exclusion that still trigger the component.
EXCLUSION_EXCEPTIONS = {
    "miopen": [
        # rocm_create_package installs the top-level license into the package
        # that the MIOpen workflow builds.
        "projects/miopen/LICENSE.md",
    ],
}

# A change to the bindings' lane definitions also runs their opt-in Windows GPU lane, so the PR
# that edits a lane proves it still works. gfx950 machines are scarce, so gfx950 runs only with
# its label or on a manual run.
HIPBLASLT_PYTHON_ALL_LANES_PATHS = [
    ".github/workflows/component-ci-hipblaslt-python.yml",
    ".github/scripts/hipblaslt_python_lanes.py",
    "projects/hipblaslt/python/scripts/ci_lane.sh",
]

# Paths that affect and will trigger all components' CI.
INFRA_PATHS = [
    ".github/workflows/component-ci.yml",
    ".github/scripts/component_ci.py",
    ".github/scripts/ci_utils.py",
    ".github/actions/ci-env/**",
]


# detect_changed_components is deliberately separate from TheRock's own change
# detection: TheRock uses prefix-based subtree matching (via repos-config.json)
# while component CI uses fnmatch glob patterns with cross-component triggers
# (e.g. rocisa triggers when stinkytofu changes because it depends on it).
def detect_changed_components(changed_files: set[str]) -> dict[str, bool]:
    infra_changed = matches_paths(changed_files, INFRA_PATHS)
    results = {}
    for key, patterns in COMPONENTS.items():
        excluded = EXCLUSIONS.get(key, [])
        exceptions = EXCLUSION_EXCEPTIONS.get(key, [])
        relevant = [
            f
            for f in changed_files
            if not matches_paths([f], excluded) or matches_paths([f], exceptions)
        ]
        results[key] = infra_changed or matches_paths(relevant, patterns)
    return results


def resolve_diff_base() -> str | None:
    """Returns the commit to diff HEAD against, or None to run every component.

    A pull request's HEAD is the merge commit, so HEAD^ (the BASE_REF default)
    is the base tip and the diff is the whole pull request. A push can land
    several commits, so it diffs against the branch's previous tip
    (PUSH_BEFORE), fetched here because the checkout is shallow. A push with no
    usable previous tip (a new branch, a force push, or a failed fetch) runs
    everything.
    """
    event = os.environ.get("GITHUB_EVENT_NAME")
    if event == "workflow_dispatch":
        return None
    if event != "push":
        base_ref = os.environ.get("BASE_REF", "HEAD^")
        return subprocess.run(
            ["git", "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    before = os.environ.get("PUSH_BEFORE", "")
    if os.environ.get("PUSH_FORCED") == "true":
        print("Force push: running every component.")
        return None
    # A push that creates a branch reports an all-zero before.
    if not COMMIT_SHA.fullmatch(before) or set(before) == {"0"}:
        print(f"No previous tip ({before!r}): running every component.")
        return None
    if not ensure_commit(before):
        print(f"::warning::Could not fetch {before}; running every component.")
        return None
    return before


def ensure_commit(sha: str) -> bool:
    """Makes sure one commit and its tree are in the shallow checkout.

    Fetches at depth 1 only when the commit is missing. Returns False, after
    printing why, when sha is not a commit SHA or the fetch fails.
    """
    if not COMMIT_SHA.fullmatch(sha):
        print(f"Not a commit SHA: {sha!r}")
        return False
    # Without GIT_NO_LAZY_FETCH, a blob-less clone fetches a missing object on
    # its own, with no depth limit.
    present = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{tree}}"],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        capture_output=True,
    )
    if present.returncode == 0:
        return True
    try:
        subprocess.run(
            ["git", "fetch", "--no-tags", "--depth=1", "origin", sha],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(e.stderr)
        return False
    return True


def write_changed_files(diff_base: str, path: Path) -> bool:
    """Writes the files that differ between diff_base and HEAD, one per line.

    Both sides of a rename are listed. Writes nothing and returns False when
    diff_base cannot be fetched.
    """
    if not ensure_commit(diff_base):
        return False
    listing = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", diff_base, "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    path.write_text(listing)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Pick the Component CI lanes that a change triggers."
    )
    parser.add_argument(
        "--diff-base",
        help="With --changed-files: the commit to diff HEAD against, "
        "as Configure CI's diff_base output gives it.",
    )
    parser.add_argument(
        "--changed-files",
        type=Path,
        metavar="PATH",
        help="Instead of picking lanes, write the files changed since "
        "--diff-base to PATH. Writes nothing when --diff-base cannot be "
        "fetched.",
    )
    args = parser.parse_args()
    if args.changed_files:
        if args.diff_base is None:
            parser.error("--changed-files needs --diff-base")
        if not write_changed_files(args.diff_base, args.changed_files):
            print(f"::warning::Could not fetch {args.diff_base}; no file list.")
        return

    # GitHub checks out the default branch for a deletion, so a diff against
    # the deleted tip would describe some other change.
    deleted = (
        os.environ.get("GITHUB_EVENT_NAME") == "push"
        and os.environ.get("PUSH_DELETED") == "true"
    )
    diff_base = None if deleted else resolve_diff_base()

    if deleted:
        print("Branch deletion: running no component.")
        changed = dict.fromkeys(COMPONENTS, False)
        all_lanes = False
    elif diff_base is None:
        changed = {key: True for key in COMPONENTS}
        all_lanes = True
    else:
        # Both sides of a rename: moving a source file to an excluded or
        # unrelated path must still trigger the component it left.
        changed_files = get_modified_paths(diff_base, detect_renames=False)
        changed = detect_changed_components(changed_files)
        all_lanes = matches_paths(changed_files, HIPBLASLT_PYTHON_ALL_LANES_PATHS)

    print(f"Diff base: {diff_base}")
    print(f"Changed components: {changed}")
    outputs = {k: str(v).lower() for k, v in changed.items()}
    # Lanes that scope their own checks diff against the same commit; empty
    # means a selected lane checks everything.
    outputs["diff_base"] = diff_base or ""
    outputs["hipblaslt_python_all_lanes"] = str(all_lanes).lower()
    set_github_output(outputs)


if __name__ == "__main__":
    main()
