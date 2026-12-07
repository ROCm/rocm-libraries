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


def progress_line(stage: str, done: int, total: int | None, unit: str, ts: int) -> str:
    """One progress line, without its newline."""
    return (
        f"{PREFIX} stage={stage} done={done} "
        f"total={'?' if total is None else total} unit={unit} ts={ts}"
    )


class Phase:
    """One phase's progress: `start()`, `advance(done)` as it goes, `end()` when it is done.

    Used as a context manager it starts on entry and ends on a normal exit; a phase that
    raises prints no end line. `clock` (seconds since the epoch) stamps each line and spaces
    the lines `advance` prints, `interval` apart (INTERVAL_SECONDS when None); `stream`
    defaults to the current `sys.stderr`."""

    def __init__(
        self,
        stage: str,
        total: int | None,
        unit: str,
        *,
        clock: Callable[[], float] = time.time,
        stream: TextIO | None = None,
        interval: float | None = None,
    ) -> None:
        if not _WORD.match(stage) or not _WORD.match(unit):
            raise ValueError(
                f"progress stage and unit must be words: {stage!r} {unit!r}"
            )
        if total is not None and total < 0:
            raise ValueError(f"progress total must not be negative: {total}")
        self.stage, self.total, self.unit = stage, total, unit
        self.done = 0
        self._clock, self._stream = clock, stream
        self._interval = INTERVAL_SECONDS if interval is None else interval
        self._printed: tuple[int, float] | None = None

    def _emit(self) -> None:
        now = self._clock()
        stream = self._stream if self._stream is not None else sys.stderr
        stream.write(
            progress_line(self.stage, self.done, self.total, self.unit, int(now)) + "\n"
        )
        stream.flush()
        self._printed = (self.done, now)

    def start(self) -> Phase:
        self.done = 0
        self._emit()
        return self

    def advance(self, done: int) -> None:
        """Record `done`; print it if it moved and `interval` passed since the last line.
        Before `start()` nothing is printed."""
        self.done = max(self.done, int(done))
        if self._printed is None:
            return
        printed, at = self._printed
        if self.done != printed and self._clock() - at >= self._interval:
            self._emit()

    def end(self, done: int | None = None) -> None:
        if done is not None:
            self.done = max(self.done, int(done))
        self._emit()

    def __enter__(self) -> Phase:
        return self.start()

    def __exit__(self, kind, value, traceback) -> None:
        if kind is None:
            self.end()
