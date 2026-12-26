#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Checks that jitkc stays isolated in the hip kernel provider (exit 1 on any violation; none allowed).

  check_jitkc_isolation.py [REPO]    REPO: the repository root (default: found from this script)

Over dnn-providers/ and projects/hipdnn/, outside documentation (docs/, *.md, *.rst):

1. jitkc lives where it is allowed (rule C, the provider changes only what builds, packages and tests jitkc). A file
   that mentions jitkc is one of:
   - the jitkc package (hip-kernel-provider/jitkc/**), the provider's jitkc module (cmake/HkpJitkc.cmake), the
     jitkc engines and adapter (src/engines/jitkc/**) and their tests (src/tests/engines/jitkc/**);
   - this check;
   - the plugin SDK's `jitkc` kernel source kind and its tests (SDK_KIND below);
   - an integration bundle's support claims (support.json);
   - a gate file (GATES below), where every mention is a comment, an option declaration of
     HIPKERNELPROVIDER_ENABLE_JITKC / HIPKERNELPROVIDER_JITKC_TESTS, or inside an
     `if(HIPKERNELPROVIDER_ENABLE_JITKC)` ... `endif()` block (CMake) or an `#if`/`#ifdef` on
     HIPDNN_ENGINE_JITKC ... `#endif` block (C++), nesting tracked.
2. The provider uses jitkc as a package (rule B): outside hip-kernel-provider/jitkc/, nothing names jitkc's internal
   targets (jitkc_client, jitkc_compiler, jitkc_jkl, $<TARGET_FILE:jitkc-worker>) or a path into its sources
   (jitkc/src/, jitkc/tests/, jitkc/tools/, jitkc/cmake/, jitkc/std/, jitkc/kb/).

jitkc's own tools/check_boundaries.py checks the other direction (rule A: jitkc names no provider path or target).
"""
import os
import re
import subprocess
import sys

HKP = "dnn-providers/hip-kernel-provider/"
SCOPE = ("dnn-providers/", "projects/hipdnn/")
ALLOWED_PREFIXES = (
    HKP + "jitkc/",
    HKP + "src/engines/jitkc/",
    HKP + "src/tests/engines/jitkc/",
)
ALLOWED_FILES = {
    HKP + "cmake/HkpJitkc.cmake",
    HKP + "src/tests/scripts/check_jitkc_isolation.py",
}
SDK = "projects/hipdnn/plugin_sdk/"
SDK_KIND = {
    SDK + "include/hipdnn_plugin_sdk/ingestor/Descriptors.hpp",
    SDK + "include/hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp",
    SDK + "include/hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp",
    SDK + "include/hipdnn_plugin_sdk/ingestor/MakeEngine.hpp",
    SDK + "tests/ingestor/TestDescriptorLoader.cpp",
    SDK + "tests/ingestor/TestDescriptors.cpp",
    SDK + "tests/ingestor/TestGenericEngine.cpp",
    SDK + "tests/ingestor/TestKernelIngestorStateManager.cpp",
}
SUPPORT_CLAIMS = re.compile(
    r"^dnn-providers/integration-tests/integration-test-bundles/.*/support\.json$"
)
GATES = {
    HKP + "CMakeLists.txt": "cmake",
    HKP + "src/engines/kernel_ingestor_engine/IngestorPacks.cpp": "cpp",
    HKP + "src/engines/kernel_ingestor_engine/IngestorPacks.hpp": "cpp",
    HKP
    + "src/tests/engines/kernel_ingestor_engine/TestKernelIngestorEngine.cpp": "cpp",
    HKP + "src/tests/core/TestContainer.cpp": "cpp",
}
DOC_EXT = (".md", ".rst")
MENTION = re.compile(r"jitkc", re.IGNORECASE)
INTERNAL = re.compile(
    r"\bjitkc_client\b|\bjitkc_compiler\b|\bjitkc_jkl\b|\$<TARGET_FILE:jitkc-worker>"
    r"|\bjitkc/(?:src|tests|tools|cmake|std|kb)/"
)
CMAKE_OPTION = re.compile(
    r"^\s*(option|cmake_dependent_option)\((HIPKERNELPROVIDER_ENABLE_JITKC|HIPKERNELPROVIDER_JITKC_TESTS)\b"
    r"|^\s*\"HIPKERNELPROVIDER_ENABLE_JITKC\" OFF\)\s*$"
)
CMAKE_IF = re.compile(r"^\s*if\s*\(", re.IGNORECASE)
CMAKE_ENDIF = re.compile(r"^\s*endif\s*\(", re.IGNORECASE)
CMAKE_GATE = re.compile(
    r"^\s*if\s*\(\s*HIPKERNELPROVIDER_ENABLE_JITKC\s*\)", re.IGNORECASE
)
CPP_IF = re.compile(r"^\s*#\s*if")
CPP_ENDIF = re.compile(r"^\s*#\s*endif")
CPP_GATE = re.compile(
    r"^\s*#\s*if(def\s+HIPDNN_ENGINE_JITKC\b|\s.*\bdefined\s*\(\s*HIPDNN_ENGINE_JITKC\s*\))"
)


def tracked_files(repo):
    out = subprocess.run(
        ["git", "-C", repo, "ls-files", "--"] + list(SCOPE),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [f for f in out.splitlines() if f]


def is_doc(path):
    return path.endswith(DOC_EXT) or "/docs/" in path or path.startswith("docs/")


def read_lines(repo, path):
    try:
        with open(os.path.join(repo, path), encoding="utf-8") as f:
            return f.read().splitlines()
    except (UnicodeDecodeError, OSError):
        return None


def ungated_mentions(lines, kind):
    """Line numbers of mentions outside a gate block, a comment or an option declaration."""
    bad = []
    stack = []  # one bool per open if: whether it is (inside) a gate
    for n, line in enumerate(lines, 1):
        stripped = line.strip()
        if kind == "cmake":
            if CMAKE_IF.match(line):
                stack.append(
                    bool(CMAKE_GATE.match(line)) or (bool(stack) and stack[-1])
                )
            elif CMAKE_ENDIF.match(line) and stack:
                stack.pop()
                continue
            comment = stripped.startswith("#")
            allowed = comment or CMAKE_OPTION.match(line)
        else:
            if CPP_IF.match(line):
                stack.append(bool(CPP_GATE.match(line)) or (bool(stack) and stack[-1]))
            elif CPP_ENDIF.match(line) and stack:
                stack.pop()
                continue
            allowed = (
                stripped.startswith("//")
                or stripped.startswith("*")
                or stripped.startswith("/*")
            )
        if MENTION.search(line) and not allowed and not (stack and stack[-1]):
            bad.append(n)
    return bad


def check(repo):
    problems = []
    for path in tracked_files(repo):
        if is_doc(path):
            continue
        lines = read_lines(repo, path)
        if lines is None:
            continue
        inside_jitkc = path.startswith(HKP + "jitkc/")
        if not inside_jitkc and path not in ALLOWED_FILES:
            for n, line in enumerate(lines, 1):
                if INTERNAL.search(line):
                    problems.append(
                        "%s:%d: names a jitkc internal (rule B): %s"
                        % (path, n, line.strip()[:140])
                    )
        if not any(MENTION.search(line) for line in lines):
            continue
        if (
            path.startswith(ALLOWED_PREFIXES)
            or path in ALLOWED_FILES
            or path in SDK_KIND
        ):
            continue
        if SUPPORT_CLAIMS.match(path):
            continue
        if path in GATES:
            for n in ungated_mentions(lines, GATES[path]):
                problems.append(
                    "%s:%d: jitkc outside its gate: %s"
                    % (path, n, lines[n - 1].strip()[:140])
                )
            continue
        first = next(n for n, line in enumerate(lines, 1) if MENTION.search(line))
        problems.append(
            "%s:%d: mentions jitkc outside the allowed places (rule C): %s"
            % (path, first, lines[first - 1].strip()[:140])
        )
    return problems


def main():
    repo = (
        os.path.abspath(sys.argv[1])
        if len(sys.argv) > 1
        else subprocess.run(
            [
                "git",
                "-C",
                os.path.dirname(os.path.abspath(__file__)),
                "rev-parse",
                "--show-toplevel",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    problems = check(repo)
    for p in problems:
        print(p)
    print("check_jitkc_isolation: %d violation(s)" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
