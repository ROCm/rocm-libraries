# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""pytest plugin: one summary line of the code-object cache per session.

Load it with ``-p rocke.tests.hsaco_cache_report``. With ``ROCKE_HSACO_CACHE``
set it gives the session its own ``ROCKE_HSACO_CACHE_SESSION`` id, which the
processes the session starts inherit (compile pools; fresh compile children
are uncached), and at the end prints the requests all of them logged::

    hsaco-cache: requests=... hits=... misses=... compile_s=... processes=... entries=... dir=...

then removes the session's log. Without the variable it does nothing. Under
pytest-xdist only the controller does this; the workers log under the id they
inherit.

With ``ROCKE_HSACO_CACHE_STATS_DIR=<dir>`` as well, the same sum is also
written to ``<dir>/<session id>.json`` (the fields of
:class:`~rocke.runtime.hsaco_cache.CacheStats`), so a runner that starts many
sessions can add them up without reading their output.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

import pytest

from ..runtime import hsaco_cache

__all__ = [
    "STATS_DIR_ENV",
    "pytest_configure",
    "pytest_terminal_summary",
    "pytest_unconfigure",
]

#: A directory each session also writes its summed counters to, as JSON.
STATS_DIR_ENV = "ROCKE_HSACO_CACHE_STATS_DIR"

_SESSION_KEY = pytest.StashKey[tuple]()


def pytest_configure(config: pytest.Config) -> None:
    root = hsaco_cache.cache_dir()
    if root is None or hasattr(config, "workerinput"):
        # An xdist worker inherits the controller's id and logs under it; the
        # controller sums and removes the log.
        return
    previous = os.environ.get(hsaco_cache.SESSION_ENV)
    session = uuid.uuid4().hex
    os.environ[hsaco_cache.SESSION_ENV] = session
    config.stash[_SESSION_KEY] = (root, session, previous)


def summary_line(root, session: str) -> str:
    """The summary of ``session``'s requests under the cache ``root``."""
    total = hsaco_cache.session_stats(root, session)
    return (
        f"hsaco-cache: requests={total.requests} hits={total.hits} "
        f"misses={total.misses} compile_s={total.compile_seconds:.1f} "
        f"processes={total.processes} "
        f"entries={len(hsaco_cache.entries(root))} dir={root}"
    )


def pytest_terminal_summary(terminalreporter) -> None:
    state = terminalreporter.config.stash.get(_SESSION_KEY, None)
    if state is not None:
        terminalreporter.write_line(summary_line(state[0], state[1]))


def pytest_unconfigure(config: pytest.Config) -> None:
    state = config.stash.get(_SESSION_KEY, None)
    if state is None:
        return
    root, session, previous = state
    stats_dir = os.environ.get(STATS_DIR_ENV, "").strip()
    if stats_dir:
        total = hsaco_cache.session_stats(root, session)
        try:
            Path(stats_dir).mkdir(parents=True, exist_ok=True)
            (Path(stats_dir) / f"{session}.json").write_text(
                json.dumps(asdict(total)) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
    try:
        hsaco_cache.session_log(root, session).unlink()
    except OSError:
        pass
    if previous is None:
        os.environ.pop(hsaco_cache.SESSION_ENV, None)
    else:
        os.environ[hsaco_cache.SESSION_ENV] = previous
