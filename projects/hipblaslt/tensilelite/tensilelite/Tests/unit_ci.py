# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Split the installed comprehensive and full pytest tiers by the gpu marker."""

from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    # TheRock's runner invokes pytest once per tier. Reuse its paths, filters,
    # timeouts and host worker count in two independent pytest sessions.
    args = [*config.invocation_params.args, "-p", f"no:{__name__}"]
    base_marker = config.getoption("markexpr")
    junit_path = config.getoption("xmlpath")

    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        suites = ET.Element("testsuites")
        for marker in ("gpu", "not gpu"):
            pass_args = args.copy()
            if marker == "gpu":
                pass_args.append("--numprocesses=0")
            else:
                pass_args = [arg for arg in pass_args if arg != "--require-gpu"]
            expression = f"({base_marker}) and {marker}" if base_marker else marker
            pass_args.extend(["-m", expression])
            report = Path(tmpdir) / f"{marker}.xml"
            if junit_path:
                pass_args.append(f"--junitxml={report}")

            result = subprocess.run(
                [sys.executable, "-m", "pytest", *pass_args], check=False
            )
            results.append(result.returncode)
            if report.is_file():
                suites.extend(ET.parse(report).getroot())
            if result.returncode not in (
                pytest.ExitCode.OK,
                pytest.ExitCode.TESTS_FAILED,
                pytest.ExitCode.NO_TESTS_COLLECTED,
            ):
                break

        if junit_path and len(suites):
            # The caller expects one report, including when a test fails.
            junit_path = Path(junit_path)
            junit_path.parent.mkdir(parents=True, exist_ok=True)
            ET.ElementTree(suites).write(
                junit_path, encoding="utf-8", xml_declaration=True
            )

    for result in results:
        if result not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            return result
    # A repro filtered by -k can legitimately select tests from just one pass.
    return min(results)
