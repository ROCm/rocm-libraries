# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


@pytest.mark.parametrize("host_only", [False, True])
def test_unit_tier_preserves_markers_and_results(tmp_path, host_only):
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    gpu\n    omit\n")
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        '    parser.addoption("--require-gpu", action="store_true")\n'
    )
    (tmp_path / "test_probe.py").write_text(
        """
import pytest

def test_host(pytestconfig):
    assert hasattr(pytestconfig, "workerinput")
    assert not pytestconfig.getoption("--require-gpu")

@pytest.mark.gpu
def test_gpu(pytestconfig):
    assert not hasattr(pytestconfig, "workerinput")
    assert pytestconfig.getoption("--require-gpu")

@pytest.mark.gpu
def test_failure():
    pytest.fail("deliberate GPU test failure")

@pytest.mark.omit
def test_filtered_out():
    pytest.fail("marker filter was lost")
"""
    )
    report = tmp_path / "report.xml"
    args = [
        sys.executable,
        "-m",
        "pytest",
        "test_probe.py",
        "-p",
        "tensilelite.Tests.unit_ci",
        "-m",
        "not omit",
        "-n",
        "2",
        "--dist=worksteal",
        "--require-gpu",
        f"--junitxml={report}",
    ]
    if host_only:
        args.extend(["-k", "test_host"])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH")])
    )
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        args,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == (0 if host_only else 1), result.stdout + result.stderr
    cases = {
        case.attrib["name"]: case.find("failure") is not None
        for case in ET.parse(report).iter("testcase")
    }
    expected = {"test_host": False}
    if not host_only:
        expected.update(test_gpu=False, test_failure=True)
    assert cases == expected
