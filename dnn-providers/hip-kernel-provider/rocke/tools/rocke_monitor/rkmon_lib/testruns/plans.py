# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A plan's contract: the fields of its jobs with their defaults, the exit-code tables, the checks, the order jobs run
in, the names of their runs, and the plans the monitor refuses.

- CONTEXT_CHECK: the check a job counts toward unless it names one ("test runs").
- KINDS, GATES, RESULTS, SELECTIONS: the words a job's `kind`, `gate`, `results` and `selection` take. A `recorded`
  job runs every test of its tiers, with the tests its selection chose in `selected_tests`.
- BASELINE_SELECTIONS: the selections whose jobs are checked against the baseline (`all`, `recorded`); a `changed` job
  is checked against its selected count alone.
- MEANINGS: the meanings an exit code may have, in an exit-code table.
- DEFAULT_EXIT_CODES: the table for a plan that declares none (0 passed, 1 failed, 3 incomplete, 77 cannot_run_here).
- DEFAULT_TIME_LIMIT_MIN: a job's limit when it declares none (240, capped at the plan input's `max_job_minutes`).
- `job(raw) -> dict`: a plan's job over its defaults: gate `blocking`, check CONTEXT_CHECK, cwd `{tree}`, results
  `exit`, selection `all` (for a `test` job), no `selected_tests`, shards 1, empty lists and maps, no declared time
  limit.
- `refusals(plan, plan_input) -> [why]`: why the plan is refused ("plan refused: <why>"): a word a field does not
  take, an exit-code table that is no table, a `test` job judged by its exit code, a name repeated, a `needs` or
  `after` that names no job or forms a loop, a shard count read from a job not in `needs`, an audit job when the input
  asks for no audit, a declared limit above `max_job_minutes`, a `selection: recorded` job with no `selected_tests`
  (a list of test names), `artifacts` that is no list, or names a path that is not inside the output folder
  (`inside`). Empty when the plan stands.
- `inside(path) -> str | None`: PATH, a path in a job's output folder, made plain (`install/` -> `install`); None when
  it is no text, empty, absolute, the folder itself, or leads out of it (`..`).
- `count_at(doc, path) -> int`: the shard count at PATH (`shards.from_output.count`) in DOC, a needed job's output
  file read as JSON: the key PATH, else the dotted path through nested keys (`standard.<family>`); a whole number from
  1. ValueError (or KeyError, TypeError) when it is not there or is no such number.
- `exit_table(plan, job) -> {int: meaning}`: the job's own table, else the plan's, else DEFAULT_EXIT_CODES.
- `meaning(table, code, killed=None) -> (meaning, reason)`: what an exit code means under TABLE. A kill (KILLED names
  it: "timed out", "cancelled", "node lost") is `incomplete` whatever the code; a code the table doesn't list is
  `failed`, "job exited <n>".
- `time_limit_min(job, max_job_minutes=None) -> int`: the job's declared limit, else DEFAULT_TIME_LIMIT_MIN, capped.
- `order(jobs) -> [name]`: the jobs' names, each after every job its `needs` and `after` name, else in plan order;
  ValueError on a loop or a name no job has.
- `run_name(name, target=None, shard=None) -> str`: a run of a job, `<name>[-<target>][-<shard>]`.
- `checks(jobs) -> [check]`: the checks the jobs count toward, CONTEXT_CHECK first: a run has one per name.
- PLACEHOLDER: a placeholder in a job's command, cwd or env, `{name}` or `{name:<argument>}`. SHELL_PLACEHOLDERS: those
  only the job script knows (its folders and its interpreter), each -> the script's variable that holds it.
- `expand(text, values) -> str`: TEXT with each placeholder replaced by its value in VALUES (keyed `name` or
  `name:<argument>`: `tree`, `output_of:build`, `label:family`), the SHELL_PLACEHOLDERS left as they are for the
  script; ValueError naming the first placeholder VALUES lacks.
"""

from __future__ import annotations

import posixpath
import re

CONTEXT_CHECK = "test runs"
KINDS = ("check", "build", "compile", "test")
GATES = ("blocking", "warning", "report")
RESULTS = ("exit", "junit", "json", "hook")
SELECTIONS = ("all", "changed", "recorded")
BASELINE_SELECTIONS = ("all", "recorded")
MEANINGS = ("passed", "failed", "incomplete", "cannot_run_here", "ci_broken", "skipped")
DEFAULT_EXIT_CODES = {0: "passed", 1: "failed", 3: "incomplete", 77: "cannot_run_here"}
DEFAULT_TIME_LIMIT_MIN = 240
PLACEHOLDER = re.compile(r"\{([a-z_]+)(?::([^{}]+))?\}")
SHELL_PLACEHOLDERS = {
    "work": "WORK",
    "output": "OUTPUT",
    "inputs": "INPUTS",
    "python": "PYTHON",
}


def job(raw: dict) -> dict:
    """A plan's job over its defaults."""
    out = {
        "owner": "",
        "gate": "blocking",
        "check": CONTEXT_CHECK,
        "requirements": {},
        "tier": "",
        "cwd": "{tree}",
        "env": {},
        "needs": [],
        "after": [],
        "artifacts": [],
        "shards": 1,
        "exit_codes": None,
        "results": "exit",
        "expect_tests": None,
        "selection": "all" if raw.get("kind") == "test" else None,
        "selection_reason": "",
        "selected_tests": None,
        "audit": False,
        "rerun_test": None,
        "offer": [],
        "time_limit_min": None,
    }
    out.update({k: v for k, v in raw.items() if v is not None})
    return out


def count_at(doc, path: str) -> int:
    """The shard count at PATH in DOC: see the module's docstring."""
    if isinstance(doc, dict) and path in doc:
        value = doc[path]
    else:
        value = doc
        for key in path.split("."):
            if not isinstance(value, dict):
                raise KeyError(path)
            value = value[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path}: {value!r} is no shard count")
    return value


def _table(raw) -> tuple[dict, list[str]]:
    """RAW (`{"<code>": meaning}`) as {int: meaning}, with its problems."""
    if not isinstance(raw, dict):
        return {}, ["exit_codes: not a table"]
    table, problems = {}, []
    for code, word in raw.items():
        try:
            n = int(code)
        except (TypeError, ValueError):
            problems.append(f"exit_codes: {code!r} is no exit code")
            continue
        if word not in MEANINGS:
            problems.append(f"exit_codes: {word!r} is no meaning")
            continue
        table[n] = word
    return table, problems


def exit_table(plan: dict, job: dict) -> dict:
    """The job's own exit-code table, else the plan's, else the default."""
    for raw in (job.get("exit_codes"), plan.get("exit_codes")):
        if raw is not None:
            return _table(raw)[0]
    return dict(DEFAULT_EXIT_CODES)


def meaning(table: dict, code, killed: str | None = None) -> tuple[str, str]:
    """What exit CODE means under TABLE, with its reason."""
    if killed:
        return "incomplete", killed
    if code in table:
        return table[code], ""
    return "failed", f"job exited {code}"


def time_limit_min(job: dict, max_job_minutes=None) -> int:
    """The job's limit in minutes: declared, else the default, capped at MAX_JOB_MINUTES."""
    limit = job.get("time_limit_min") or DEFAULT_TIME_LIMIT_MIN
    return min(int(limit), int(max_job_minutes)) if max_job_minutes else int(limit)


def order(jobs: list[dict]) -> list[str]:
    """The jobs' names, each after the jobs it names in `needs` and `after`."""
    names = [j["name"] for j in jobs]
    deps = {
        j["name"]: list(j.get("needs") or []) + list(j.get("after") or []) for j in jobs
    }
    for name, ds in deps.items():
        for d in ds:
            if d not in deps:
                raise ValueError(f"{name}: needs or after names no job: {d}")
    done: list[str] = []
    state: dict = {}

    def visit(name: str, path: tuple) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            raise ValueError(
                "needs and after form a loop: " + " -> ".join(path + (name,))
            )
        state[name] = "visiting"
        for d in deps[name]:
            visit(d, path + (name,))
        state[name] = "done"
        done.append(name)

    for name in names:
        visit(name, ())
    return done


def run_name(name: str, target: str | None = None, shard: int | None = None) -> str:
    """A run of job NAME: `<name>[-<target>][-<shard>]`."""
    return "-".join(
        [name] + ([target] if target else []) + ([str(shard)] if shard else [])
    )


def expand(text: str, values: dict) -> str:
    """TEXT with its placeholders replaced from VALUES, the script's own left in place."""

    def one(m: re.Match) -> str:
        if m.group(1) in SHELL_PLACEHOLDERS and m.group(2) is None:
            return m.group(0)
        key = m.group(1) + (f":{m.group(2)}" if m.group(2) is not None else "")
        if values.get(key) is None:
            raise ValueError(f"{m.group(0)}: no value for this placeholder here")
        return str(values[key])

    return PLACEHOLDER.sub(one, str(text))


def checks(jobs: list[dict]) -> list[str]:
    """The checks the jobs count toward, the context's own first."""
    out = [CONTEXT_CHECK]
    for j in jobs:
        c = j.get("check") or CONTEXT_CHECK
        if c not in out:
            out.append(c)
    return out


def inside(path) -> str | None:
    """PATH made plain inside the output folder, or None."""
    if not isinstance(path, str) or not path or path.startswith("/"):
        return None
    plain = posixpath.normpath(path)
    if plain == "." or plain == ".." or plain.startswith("../"):
        return None
    return plain


def _words(j: dict) -> list[str]:
    name = j.get("name")
    out = []
    for field, words in (
        ("kind", KINDS),
        ("gate", GATES),
        ("results", RESULTS),
        ("selection", SELECTIONS),
    ):
        if j.get(field) is not None and j.get(field) not in words:
            out.append(
                f"{name}: {field} {j.get(field)!r} is not one of {', '.join(words)}"
            )
    if not isinstance(j.get("command"), list) or not j.get("command"):
        out.append(f"{name}: command is not an argument list")
    if j.get("exit_codes") is not None:
        out += [f"{name}: {p}" for p in _table(j["exit_codes"])[1]]
    return out


def refusals(plan: dict, plan_input: dict) -> list[str]:
    """Why PLAN is refused for PLAN_INPUT; empty when it stands."""
    raw_jobs = plan.get("jobs") or []
    out: list[str] = []
    if plan.get("exit_codes") is not None:
        out += _table(plan["exit_codes"])[1]
    seen: set = set()
    for raw in raw_jobs:
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            out.append("a job has no name")
            continue
        if name in seen:
            out.append(f"{name}: the name is repeated")
        seen.add(name)
    jobs = [
        job(r) for r in raw_jobs if isinstance(r.get("name"), str) and r.get("name")
    ]
    limit = (plan_input.get("limits") or {}).get("max_job_minutes")
    for j in jobs:
        out += _words(j)
        if j["selection"] == "recorded" and not isinstance(j["selected_tests"], list):
            out.append(f"{j['name']}: a selection: recorded job has no selected_tests")
        if not isinstance(j["artifacts"], list):
            out.append(f"{j['name']}: artifacts is no list of paths")
        for a in j["artifacts"] if isinstance(j["artifacts"], list) else []:
            if inside(a) is None:
                out.append(
                    f"{j['name']}: artifacts names {a!r}, no path inside the output folder"
                )
        if j["kind"] == "test" and j["results"] == "exit":
            out.append(
                f"{j['name']}: a test job judged by its exit code can't count its tests"
            )
        for d in list(j["needs"]) + list(j["after"]):
            if d not in seen:
                out.append(f"{j['name']}: needs or after names no job: {d}")
        source = (
            j["shards"].get("from_output") if isinstance(j["shards"], dict) else None
        )
        if source and source.get("job") not in j["needs"]:
            out.append(
                f"{j['name']}: its shard count is read from {source.get('job')}, which it doesn't need"
            )
        if j["audit"] and not plan_input.get("audit"):
            out.append(f"{j['name']}: an audit job, and the input asks for no audit")
        if j["time_limit_min"] is not None and limit and j["time_limit_min"] > limit:
            out.append(
                f"{j['name']}: time_limit_min {j['time_limit_min']} is above max_job_minutes {limit}"
            )
    if not any("names no job" in p for p in out) and len(seen) == len(jobs):
        try:
            order(jobs)
        except ValueError as e:
            out.append(str(e))
    return out
