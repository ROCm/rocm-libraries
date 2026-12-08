# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Machine-readable progress for job schedulers and pipelines.

A long phase (training a model, a feature search) prints one line to stderr at its start,
at its end, and at most every INTERVAL_SECONDS while it advances:

    UHD_PROGRESS stage=<phase> done=<n> total=<n|?> unit=<word> ts=<unix seconds>

`done` counts `unit`s finished out of `total` within that phase (`?` when no sound bound is
known), and only grows within it; a phase that stops early (early stopping, a search that
converges) ends with done below total. A new phase, or a new total or unit, restarts the
count. Stdout and every file a command writes are the same with or without these lines.

The lines are advisory: once stderr is missing or a line cannot be written to it (closed, or
its reader went away), the process prints no further progress line and carries on.
"""
from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable
from typing import TextIO

PREFIX = "UHD_PROGRESS"
#: A phase that advances prints at most once per this many seconds between its start and end.
INTERVAL_SECONDS = 30.0
_WORD = re.compile(r"[A-Za-z][\w-]*\Z")
#: Set once a progress line could not be written; no later line is tried.
_silenced = False


def progress_line(stage: str, done: int, total: int | None, unit: str, ts: int) -> str:
    """One progress line, without its newline."""
    return (
        f"{PREFIX} stage={stage} done={done} "
        f"total={'?' if total is None else total} unit={unit} ts={ts}"
    )


class Phase:
    """One phase's progress: `start()`, `advance(done)` as it goes, `end()` when it is done.

    Used as a context manager it starts on entry and ends on a normal exit; a phase that
    raises prints no end line. `clock` (seconds since the epoch) stamps each line; `ticker`
    (a monotonic clock, so a wall-clock step cannot hold lines back) spaces the lines
    `advance` prints, `interval` apart (INTERVAL_SECONDS when None); `stream` defaults to
    the current `sys.stderr`. A phase made with `enabled=False` prints nothing, so a caller
    drives it the same whether it reports or not; `advance` and `end` print nothing before
    `start()`."""

    def __init__(
        self,
        stage: str,
        total: int | None,
        unit: str,
        *,
        clock: Callable[[], float] = time.time,
        ticker: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
        interval: float | None = None,
        enabled: bool = True,
    ) -> None:
        if not _WORD.match(stage) or not _WORD.match(unit):
            raise ValueError(
                f"progress stage and unit must be words: {stage!r} {unit!r}"
            )
        if total is not None and total < 0:
            raise ValueError(f"progress total must not be negative: {total}")
        self.stage, self.total, self.unit = stage, total, unit
        self.done = 0
        self._clock, self._ticker, self._stream = clock, ticker, stream
        self._interval = INTERVAL_SECONDS if interval is None else interval
        self._printed: tuple[int, float] | None = None
        self._enabled = enabled

    def _emit(self) -> None:
        global _silenced
        self._printed = (self.done, self._ticker())
        if _silenced:
            return
        stream = self._stream if self._stream is not None else sys.stderr
        if stream is None:  # fd 2 was closed when Python started
            _silenced = True
            return
        try:
            stream.write(
                progress_line(
                    self.stage, self.done, self.total, self.unit, int(self._clock())
                )
                + "\n"
            )
            stream.flush()
        except (OSError, ValueError):  # a reader that went away; a closed stream
            _silenced = True

    def start(self) -> Phase:
        self.done = 0
        if self._enabled:
            self._emit()
        return self

    def advance(self, done: int) -> None:
        """Record `done`; print it if it moved and `interval` passed since the last line."""
        self.done = max(self.done, int(done))
        if self._printed is None:
            return
        printed, at = self._printed
        if self.done != printed and self._ticker() - at >= self._interval:
            self._emit()

    def end(self, done: int | None = None) -> None:
        if done is not None:
            self.done = max(self.done, int(done))
        if self._printed is not None:
            self._emit()

    def __enter__(self) -> Phase:
        return self.start()

    def __exit__(self, kind, value, traceback) -> None:
        if kind is None:
            self.end()
