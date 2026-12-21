# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check that an invalid hipsparse-bench command fails before benchmarking."""

import re
import subprocess
import sys


def expect_failure(diagnostic, *command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # A signal is not a normal diagnostic exit, even if the message was printed first.
    if result.returncode <= 0:
        raise AssertionError(f"Expected a nonzero exit, got {result.returncode}:\n{result.stdout}")
    if not re.search(diagnostic, result.stdout, re.DOTALL):
        raise AssertionError(f"Missing diagnostic /{diagnostic}/:\n{result.stdout}")

    # Sweeps print a progress banner by default, but --bench-std prints timing columns.
    forbidden = (
        r"start benchmarking|benchmarking done|msec|GFlop/s|GB/s|"
        r"hipsparse_bench error:|Query device|Usage:|SPARSE function to test"
    )
    if re.search(forbidden, result.stdout):
        raise AssertionError(f"Unexpected benchmark, device or help output:\n{result.stdout}")


if __name__ == "__main__":
    expect_failure(sys.argv[2], sys.argv[1], *sys.argv[3:])
