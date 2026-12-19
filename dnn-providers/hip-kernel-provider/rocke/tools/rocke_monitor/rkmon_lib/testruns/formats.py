# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The formats of the files test runs exchange: every hook's input and output, the plan, the results file, the run
summary and the built-in preflight's input. Each file names its `format` and its `edition`.

- EDITIONS: each format's name -> the editions this code reads, in order; it writes the last (`stamped`).
- A format is a spec of its fields (FIELDS[name][edition]): `Obj(fields, required=(), scalar=False)`, an object that
  may hold those fields alone, each with its value's spec, the fields REQUIRED names among them (SCALAR: a value that
  is no object is taken as it is, as a job's `shards` is a number or an object); `ListOf(spec)`, a list of such values;
  ANY, a value taken as data, which the monitor never reads by its fields (a free map such as `properties` or
  `options`, a list of words, a number, a text).
- REPOSITORY_WRITTEN: the formats a repository's own code writes (a job's results file), which may carry `min_reader`
  beside `edition`: the oldest reader edition that reads the document correctly.
- `check(doc, name) -> [problem]`: DOC read as format NAME. Its `format` must be NAME and its `edition` one this code
  reads (EDITIONS): a side that gets an edition it does not know refuses it ("edition: 2 is an edition the reader
  can't read (it reads 1)"). Then every field, at every depth, must be one its spec knows: a reader never passes over
  a field it does not know, so any new field means a new edition. Each problem names the field by its path:
  `jobs[2].requirements.gpu: a field edition 1 does not have`.
  A REPOSITORY_WRITTEN document with `min_reader` (a whole number from 1) is read when `min_reader` is at most the
  highest edition this code reads, whatever its `edition`: at its edition when this code reads that one, else at the
  highest, its fields checked but the ones that edition does not have passed over. A higher `min_reader` is refused
  ("min_reader: 4 is above edition 3, the highest this monitor reads"). Without `min_reader` the rule above holds.
- `read(doc, name) -> dict`: DOC when `check` finds nothing, else `Refused` (a ValueError) with the problems.
- `stamped(name, body) -> dict`: BODY with NAME's `format` and the edition this code writes, first.
- CANNOT_RUN_HERE: the spec of a `cannot_run_here` block (`kind`, and `missing`, `job` or `reason`), which the
  preflight, the classify hook and the results file give alike.
"""

from __future__ import annotations

from typing import NamedTuple


class Obj(NamedTuple):
    fields: dict
    required: tuple = ()
    scalar: bool = False


class ListOf(NamedTuple):
    item: object


ANY = None


class Refused(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems) or "refused")


CANNOT_RUN_HERE = Obj(
    {"kind": ANY, "missing": ANY, "job": ANY, "reason": ANY}, required=("kind",)
)
RESOURCE = Obj({"name": ANY, "owner": ANY}, required=("name",))
REQUIREMENTS = Obj(
    {
        "os": ANY,
        "programs": ANY,
        "python_modules": ANY,
        "resources": ListOf(RESOURCE),
        "accelerator": Obj({"targets": ANY, "devices": ANY}, required=("targets",)),
        "exclusive_machine": ANY,
        "runner": ANY,
    }
)
JOB = Obj(
    {
        "name": ANY,
        "kind": ANY,
        "owner": ANY,
        "gate": ANY,
        "check": ANY,
        "requirements": REQUIREMENTS,
        "tier": ANY,
        "command": ANY,
        "cwd": ANY,
        "env": ANY,
        "needs": ANY,
        "after": ANY,
        "artifacts": ANY,
        "shards": Obj(
            {
                "from_output": Obj(
                    {"job": ANY, "file": ANY, "count": ANY},
                    required=("job", "file", "count"),
                )
            },
            required=("from_output",),
            scalar=True,
        ),
        "exit_codes": ANY,
        "results": ANY,
        "expect_tests": ANY,
        "selection": ANY,
        "selection_reason": ANY,
        "selected_tests": ANY,
        "audit": ANY,
        "rerun_test": ANY,
        "offer": ANY,
        "time_limit_min": ANY,
    },
    required=("name", "kind", "command"),
)
RUNNER = Obj(
    {
        "name": ANY,
        "accelerator": ANY,
        "devices": ANY,
        "blocking": ANY,
        "labels": ANY,
        "capabilities": Obj(
            {
                "os": ANY,
                "programs": ANY,
                "python_modules": ANY,
                "resources": ListOf(RESOURCE),
                "exclusive_machine": ANY,
            }
        ),
    },
    required=("name",),
)
TEST = Obj(
    {
        "tier": ANY,
        "module": ANY,
        "test": ANY,
        "status": ANY,
        "base": ANY,
        "reason": ANY,
        "log_hint": ANY,
        "tail": ANY,
        "reproduce": ANY,
        "properties": ANY,
    },
    required=("test", "status"),
)
STEP = Obj(
    {
        "name": ANY,
        "verdict": ANY,
        "exit_code": ANY,
        "command": ANY,
        "log": ANY,
        "junit": ANY,
    },
    required=("name", "verdict"),
)
HEAD = {"format": ANY, "edition": ANY}
MIN_READER = "min_reader"

FIELDS = {
    "testruns.plan_input": {
        1: Obj(
            {
                **HEAD,
                "context": ANY,
                "context_kind": ANY,
                "repository": ANY,
                "base_branch": ANY,
                "base_sha": ANY,
                "head_sha": ANY,
                "merge_sha": ANY,
                "pr": ANY,
                "base_age_days": ANY,
                "tree": ANY,
                "base_tree": ANY,
                "changed_files": ANY,
                "since_sha": ANY,
                "runners": ListOf(RUNNER),
                "overrides": Obj({"tier_at_least": ANY, "added_runners": ANY}),
                "options": ANY,
                "audit": ANY,
                "limits": Obj({"max_job_minutes": ANY}),
            },
            required=("context", "context_kind", "runners"),
        )
    },
    "testruns.plan": {
        1: Obj(
            {
                **HEAD,
                "exit_codes": ANY,
                "jobs": ListOf(JOB),
                "not_placed": ListOf(Obj({"job": ANY, "why": ANY})),
                "selection": Obj({"source": ANY, "tiers": ANY}),
                "notes": ANY,
            },
            required=("jobs",),
        )
    },
    "testruns.preflight_input": {
        1: Obj(
            {
                **HEAD,
                "runner": ANY,
                "accelerator": ANY,
                "devices": ANY,
                "pins": ANY,
                "requirements": REQUIREMENTS,
                "work": ANY,
                "output": ANY,
            }
        )
    },
    "testruns.preflight": {
        1: Obj(
            {
                **HEAD,
                "verdict": ANY,
                "facts": ANY,
                "reason": ANY,
                "cannot_run_here": CANNOT_RUN_HERE,
            },
            required=("verdict",),
        )
    },
    # The built-in preflight's own input (preflight.py): what the job asks of the node, with the paths it needs, which
    # never reach a hook.
    "testruns.check_input": {
        1: Obj(
            {
                **HEAD,
                "os": ANY,
                "programs": ANY,
                "python_modules": ANY,
                "folders": ANY,
                "trees": ListOf(
                    Obj(
                        {
                            "component": ANY,
                            "path": ANY,
                            "owner": ANY,
                            "from": ANY,
                            "version_file": ANY,
                            "version": ANY,
                        },
                        required=("component", "path"),
                    )
                ),
                "devices": ANY,
                "recheck": ListOf(
                    Obj({"stop": ANY, "path": ANY}, required=("stop", "path"))
                ),
                "work": ANY,
                "output": ANY,
            }
        )
    },
    "testruns.classify_input": {
        1: Obj(
            {
                **HEAD,
                "job": ANY,
                "output": ANY,
                "monitor_findings": ANY,
                "failures": ListOf(
                    Obj({"test": ANY, "module": ANY, "reason": ANY}, required=("test",))
                ),
            }
        )
    },
    "testruns.classify": {
        1: Obj(
            {
                **HEAD,
                "labels": ListOf(
                    Obj(
                        {"test": ANY, "label": ANY, "reason": ANY},
                        required=("test", "label"),
                    )
                ),
                "cannot_run_here": CANNOT_RUN_HERE,
            }
        )
    },
    "testruns.parse_input": {1: Obj({**HEAD, "job": ANY, "output": ANY})},
    "testruns.parse": {1: Obj({**HEAD, "refused": ANY}, required=("refused",))},
    "testruns.prepare_input": {
        1: Obj({**HEAD, "environment": ANY, "component": ANY, "pin": ANY, "into": ANY})
    },
    "testruns.prepare": {
        1: Obj({**HEAD, "prepared": ANY, "bytes": ANY}, required=("prepared",))
    },
    "testruns.results": {
        1: Obj(
            {
                **HEAD,
                "complete": ANY,
                "environment": ANY,
                "selection": Obj(
                    {
                        "tier": ANY,
                        "filter": ANY,
                        "shard": ANY,
                        "selected": ANY,
                        "total": ANY,
                    }
                ),
                "steps": ListOf(STEP),
                "tests": ListOf(TEST),
                "cannot_run_here": CANNOT_RUN_HERE,
            },
            required=("tests",),
        )
    },
    "testruns.run_summary": {
        1: Obj(
            {
                **HEAD,
                "run": ANY,
                "context": ANY,
                "outcome": ANY,
                "counts": ANY,
                "stack": ANY,
                "owners": ANY,
                "gates": ANY,
                "comparison": ANY,
                "not_placed": ANY,
                "selection": ANY,
                "pins": ANY,
            },
            required=("run", "outcome"),
        )
    },
}
EDITIONS = {name: tuple(sorted(by)) for name, by in FIELDS.items()}
REPOSITORY_WRITTEN = ("testruns.results",)


def _walk(value, spec, path: str, out: list, unknown: bool = True) -> None:
    if spec is ANY:
        return
    if isinstance(spec, ListOf):
        if not isinstance(value, list):
            out.append(f"{path}: should be a list")
            return
        for i, item in enumerate(value):
            _walk(item, spec.item, f"{path}[{i}]", out, unknown)
        return
    if not isinstance(value, dict):
        if not spec.scalar:
            out.append(f"{path}: should be an object")
        return
    where = f"{path}." if path else ""
    for name in spec.required:
        if name not in value:
            out.append(f"{where}{name}: missing")
    for name, item in value.items():
        if name not in spec.fields:
            if unknown:
                out.append(f"{where}{name}: a field this edition does not have")
            continue
        _walk(item, spec.fields[name], f"{where}{name}", out, unknown)


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check(doc, name: str) -> list[str]:
    """The problems of DOC read as format NAME: see the module's docstring."""
    if name not in FIELDS:
        raise ValueError(f"{name} is no format of test runs")
    if not isinstance(doc, dict):
        return [f"{name}: not an object"]
    if doc.get("format") != name:
        return [f"format: {doc.get('format')!r}, not {name}"]
    edition = doc.get("edition")
    known = EDITIONS[name]
    if name in REPOSITORY_WRITTEN and MIN_READER in doc:
        floor = doc[MIN_READER]
        if not _whole(floor) or floor < 1:
            return [f"{MIN_READER}: {floor!r} should be a whole number from 1"]
        if floor > known[-1]:
            return [
                f"{MIN_READER}: {floor} is above edition {known[-1]}, the highest this monitor reads"
            ]
        at = edition if _whole(edition) and edition in FIELDS[name] else known[-1]
        out: list[str] = []
        body = {k: v for k, v in doc.items() if k != MIN_READER}
        _walk(body, FIELDS[name][at], "", out, unknown=False)
        return out
    if not _whole(edition) or edition not in FIELDS[name]:
        words = ", ".join(str(e) for e in known)
        return [
            f"edition: {edition!r} is an edition the reader can't read (it reads {words})"
        ]
    out = []
    _walk(doc, FIELDS[name][edition], "", out)
    return [
        p.replace(": a field this edition", f": a field edition {edition}") for p in out
    ]


def read(doc, name: str) -> dict:
    """DOC as format NAME, or Refused with its problems."""
    problems = check(doc, name)
    if problems:
        raise Refused(problems)
    return doc


def stamped(name: str, body: dict) -> dict:
    """BODY with NAME's format and the edition this code writes, first."""
    if name not in FIELDS:
        raise ValueError(f"{name} is no format of test runs")
    rest = {k: v for k, v in body.items() if k not in HEAD}
    return {"format": name, "edition": EDITIONS[name][-1], **rest}
