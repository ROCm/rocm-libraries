# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The test harness runs the client at ClientLogLevel 0 unless the user overrides it.

tensileArgs builds the Tensile arguments of every test-suite Tensile call (the
tensile_args fixture). It passes ClientLogLevel=0 before any user-supplied
--global-parameters, so a user-supplied ClientLogLevel wins.
"""

import argparse

import pytest

from tensilelite import run
from tensile_args import tensileArgs

pytestmark = pytest.mark.unit


def _clientLogLevel(args):
    """ClientLogLevel that Tensile's command-line parsing gives for ``args``."""
    argParser = argparse.ArgumentParser()
    run.addCommonArguments(argParser)
    return run.argUpdatedGlobalParameters(argParser.parse_args(args)).get("ClientLogLevel")


def test_client_log_level_0_without_options():
    args = tensileArgs({}.get, None)

    assert args == ["--global-parameters", "ClientLogLevel=0"]
    assert _clientLogLevel(args) == 0


def test_all_options():
    options = {
        "--tensile-options": "--cxx-compiler,/usr/bin/amdclang++",
        "--global-parameters": "CheckASMCodeSize=True",
        "--prebuilt-client": "/path/to/client",
        "--gpu-targets": "gfx950",
    }

    assert tensileArgs(options.get, "/tmp/lock") == [
        "--client-lock", "/tmp/lock",
        "--global-parameters", "ClientLogLevel=0",
        "--cxx-compiler", "/usr/bin/amdclang++",
        "--global-parameters", "CheckASMCodeSize=True",
        "--prebuilt-client", "/path/to/client",
        "--gpu-targets", "gfx950",
    ]


def test_no_common_build_drops_prebuilt_client():
    options = {"--no-common-build": True, "--prebuilt-client": "/path/to/client"}

    assert "--prebuilt-client" not in tensileArgs(options.get, None)


def test_world_marker_becomes_world_filter_after_user_parameters():
    options = {"--global-parameters": "WorldFilter=[8]", "--gpu-targets": "gfx950"}

    assert tensileArgs(options.get, None, (2, 4)) == [
        "--global-parameters", "ClientLogLevel=0",
        "--global-parameters", "WorldFilter=[8]",
        "--global-parameters", "WorldFilter=[2, 4]",
        "--gpu-targets", "gfx950",
    ]


def _clientTimeout(args):
    """ClientTimeout that Tensile's command-line parsing gives for ``args``."""
    argParser = argparse.ArgumentParser()
    run.addCommonArguments(argParser)
    return run.argUpdatedGlobalParameters(argParser.parse_args(args)).get("ClientTimeout")


def test_client_timeout_becomes_a_global_parameter():
    args = tensileArgs({"--client-timeout": 3600}.get, None)

    assert args == [
        "--global-parameters", "ClientLogLevel=0",
        "--global-parameters", "ClientTimeout=3600",
    ]
    assert _clientTimeout(args) == 3600


def test_zero_client_timeout_adds_nothing():
    assert tensileArgs({"--client-timeout": 0}.get, None) == ["--global-parameters", "ClientLogLevel=0"]


def test_user_client_timeout_comes_after_and_wins():
    options = {"--client-timeout": 3600, "--global-parameters": "ClientTimeout=0"}

    assert _clientTimeout(tensileArgs(options.get, None)) == 0


@pytest.mark.parametrize("option,value", [
    ("--global-parameters", "ClientLogLevel=3"),
    ("--tensile-options", "--global-parameters,ClientLogLevel=3"),
])
def test_user_client_log_level_comes_after_and_wins(option, value):
    args = tensileArgs({option: value}.get, None)

    assert args.index("ClientLogLevel=0") < args.index("ClientLogLevel=3")
    assert _clientLogLevel(args) == 3
