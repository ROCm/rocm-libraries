# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Backends: where test-run jobs run. Each type is one module of this package, found through REGISTRY; a new type is a
new module and a REGISTRY line, with no change to the rest of test runs.

The contract, every backend's (Backend; a module's class gives each operation):
- `describe() -> dict`: what it offers: `kinds` (the component kinds it runs), `exclusive_machine` (whether it gives a
  machine of its own), `placement_fields`, `max_job_minutes` (None: no limit of its own), `slots` (None: no cap),
  `storage` (its storage folders, which `allow_writable_parents` concerns).
- `busy() -> int`: its jobs that hold a place now (for its `slots`).
- `stage(job, files) -> dict`: puts what JOB needs where it runs: `tree` (a shallow git repository holding exactly the
  commits the job may ask about: base and merge for review, the tip for nightly and weekly), `base_tree` (the base
  commit's files, when FILES asks for them), `outputs` ({job: folder}: for `{output_of:<job>}`, the outputs FILES
  names, {job: [(shard folder, collected output folder, the try's job name)]}, each with the artifacts the backend
  kept of that try) and `artifacts` (the folder it keeps the run's artifacts in, or None).
- `submit(spec, avoid=(), exclusive=False) -> handle | None`: starts the job script that script.write makes of SPEC
  (with its `check_input`, `dest`, `name`, `staged`); None when it has no place now (the job waits). A handle is
  data the run's record keeps.
- `poll(handles) -> [{state, node, lost}]`: `queued`, `running` or `done` per handle; `lost` when it ended with no
  record (killed, its node lost).
- `cancel(handle)`: stops the job and its process group, and deletes its work folder.
- `list_ours() -> [handle]`: every job of this monitor the backend knows, so jobs no record names are cancelled.
- `collect(handle) -> folder`: the job's folder of the monitor's: its `output` (artifacts left out: they stay with
  the backend for the jobs that need them) and its `record` (script.RECORD_FILES).
- `release(run_id)`: once run RUN_ID ended, removes what the backend staged for it: its trees, the outputs it
  gathered and the artifacts it kept.
- `prepared(component, pin) -> path | None`: where a component the backend prepares sits for PIN.
- `prepare(component, pin) -> path | None`: the default preparation of a component kind for PIN.
- `prune(keep) -> [path]`: removes prepared parts whose pins are not in KEEP; what it removed.

- REGISTRY: a backend type -> its module, which names its class `BACKEND`.
- `make(name, settings, **where) -> Backend`: backend NAME (settings.backends' entry SETTINGS) of its type;
  ValueError for a type REGISTRY lacks.
"""

from __future__ import annotations

import importlib

REGISTRY = {"local": "rkmon_lib.testruns.backends.local"}


class Backend:
    """The backend contract: see the package's docstring."""

    TYPE = ""

    def __init__(self, name: str, settings: dict):
        self.name, self.settings = name, dict(settings)

    def describe(self) -> dict:
        raise NotImplementedError

    def busy(self) -> int:
        raise NotImplementedError

    def stage(self, job: dict, files: dict) -> dict:
        raise NotImplementedError

    def submit(self, spec: dict, avoid=(), exclusive: bool = False):
        raise NotImplementedError

    def poll(self, handles: list) -> list:
        raise NotImplementedError

    def cancel(self, handle: dict) -> None:
        raise NotImplementedError

    def list_ours(self) -> list:
        raise NotImplementedError

    def collect(self, handle: dict) -> str:
        raise NotImplementedError

    def release(self, run_id: str) -> None:
        raise NotImplementedError

    def prepared(self, component: dict, pin) -> str | None:
        raise NotImplementedError

    def prepare(self, component: dict, pin) -> str | None:
        raise NotImplementedError

    def prune(self, keep) -> list:
        raise NotImplementedError


def make(name: str, settings: dict, **where) -> Backend:
    """Backend NAME of its type."""
    kind = settings.get("type")
    if kind not in REGISTRY:
        raise ValueError(f"{name}: no backend of type {kind!r} here")
    return importlib.import_module(REGISTRY[kind]).BACKEND(name, settings, **where)
