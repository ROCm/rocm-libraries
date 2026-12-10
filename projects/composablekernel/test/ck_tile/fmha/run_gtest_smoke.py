# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    binary, test_filter, expected = sys.argv[1:]
    expected = int(expected)
    # Pinned GTest lacks fail-on-zero-selection, and CTest skip regexes override failures.
    with tempfile.TemporaryDirectory(prefix="fmha-smoke-") as directory:
        report_path = Path(directory) / "result.json"
        result = subprocess.run(
            [
                binary,
                f"--gtest_filter={test_filter}",
                f"--gtest_output=json:{report_path}",
            ],
            check=False,
        )
        if result.returncode != 0:
            print(
                f"Smoke binary exited with status {result.returncode}", file=sys.stderr
            )
            return 1
        try:
            report = json.loads(report_path.read_text())
            tests = [
                test for suite in report["testsuites"] for test in suite["testsuite"]
            ]
            if (
                expected <= 0
                or report["tests"] != expected
                or len(tests) != expected
                or report["failures"]
                or report["errors"]
                or any(test.get("failures") for test in tests)
            ):
                print(
                    f"Expected exactly {expected} successful or skipped tests",
                    file=sys.stderr,
                )
                return 1
            completed = sum(test["result"] == "COMPLETED" for test in tests)
            skipped = sum(test["result"] == "SKIPPED" for test in tests)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Invalid GTest JSON report: {error}", file=sys.stderr)
            return 1
    if completed == expected:
        return 0
    if skipped == expected:
        return 77
    print(
        f"Incomplete smoke run: {completed} passed, {skipped} skipped", file=sys.stderr
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
