# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pytest plugin: how long each test took, for ``tests/conv_check.py``.

It does nothing unless ``ROCKE_CONV_CHECK_TIMES_DIR`` names a directory; then
each pytest process appends one JSON line per test there (the test file's
absolute path with "/" separators, the node name after the file, the seconds
of its setup, call and teardown), and one line with ``started`` before the
test's setup: a test with that line and no other is the one its process
was running when it ended (a time limit that ends the process, a crash).
Loaded through ``PYTEST_PLUGINS``, so the worker processes of
``rocke.tests.ctest_workers`` record their tests too. These are test
durations, not kernel timings.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

TIMES_DIR_ENV = "ROCKE_CONV_CHECK_TIMES_DIR"


class _Times:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._out = (directory / f"{os.getpid()}-{uuid.uuid4().hex}.jsonl").open(
            "a", encoding="utf-8", buffering=1
        )
        self._seconds: dict[str, float] = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        fields = {
            "file": item.path.resolve().as_posix(),
            "node": item.nodeid.partition("::")[2],
            "started": True,
        }
        self._out.write(json.dumps(fields) + "\n")

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item):
        report = (yield).get_result()
        seconds = self._seconds.get(item.nodeid, 0.0) + report.duration
        if report.when != "teardown":
            self._seconds[item.nodeid] = seconds
            return
        self._seconds.pop(item.nodeid, None)
        fields = {
            "file": item.path.resolve().as_posix(),
            "node": item.nodeid.partition("::")[2],
            "seconds": seconds,
        }
        self._out.write(json.dumps(fields) + "\n")

    def pytest_unconfigure(self) -> None:
        self._out.close()


def pytest_configure(config: pytest.Config) -> None:
    directory = os.environ.get(TIMES_DIR_ENV)
    if directory and not config.option.collectonly:
        config.pluginmanager.register(_Times(Path(directory)), "rocke-conv-check-times")
