# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A test run: its record, its jobs' tries on the backends, and how each job ends.

A run is made from a placed plan (`new`) and moved on by `advance`, one pass at a time, until every job is done or not
run. Its record is a run as outcome.outcome reads it, with what moving it on needs.

- MINUTE_S: the seconds in a minute of a job's limit (60).
- RUNS: the run records' folder in the test runs' state folder (`runs`, one folder per run, its record RECORD,
  `run.json`, and `jobs/<run of a job>/try-<n>/` per try, the job's collected `output` and `record`). INDEX: the index
  of runs in the test runs' state folder (`runs.jsonl`), one line per run.
- `run_id(shas, pr=None, now=None) -> str`: `<UTC date-time>-<short sha>`, plus `-pr<N>` for review; the head's short
  sha for review, else the base's.
- `new(context, plan, placements, not_placed, shas, *, pr=None, draft=False, now=None) -> run`: the record of a new run
  of CONTEXT (settings.context) from its plan (hooks.plan's `plan`, `placements`, `not_placed`). One entry per
  placement and shard (plans.run_name), `waiting`: a job with a plain shard count gets one per shard; a job whose
  count comes from a needed job's output (`shards: {from_output: {job, file, count}}`, plans.count_at) gets one
  entry, split into its shards when that job ends, or INCOMPLETE "shard count unreadable from <job>".
- `folder(store, run_id) -> path`: the run's folder. `save(store, run)`: its record written whole, and its index line
  the first time. `load(store, run_id) -> run`. `index(store) -> [line]`: the index's lines (id, context, pr, shas,
  started), oldest first.
- `backends_for(cfg, store, repo, work_root) -> {name: Backend}`: each backend of the settings (settings.backends)
  made of its type (backends.make), the `local` backend's work under WORK_ROOT.
- StagingFailed: a backend that could not stage a job (an infrastructure failure, "staging failed: <why>").
- `Where`: what `advance` reads: the context, the settings' runners and environments, the placement views and order,
  the backends, the pins (`pins(env) -> {component: pin}`, envs.Ledger's) and the store. `where(cfg, store,
  context_name, backends, pins)` makes it from the settings.
- `advance(run, where) -> [line]`: one pass over the run's entries, in plan order, and what it did:
  - a waiting entry whose `needs` all ended GREEN and whose `after` all ended is submitted (the job script of
    script.write, with its placeholders expanded, its activation pieces and its preflight input); a needed job that
    did not end GREEN makes it INCOMPLETE, "blocked by <run> (<outcome>)", and a needed job not placed, "blocked by
    <job> (not placed)"; a backend with no place now (`slots`) leaves it waiting;
  - a running entry is polled; once done, its record and results are judged (outcome.judge);
  - an INCOMPLETE try is tried again while the context's `infra_retries` allow, avoiding the nodes it ran on, except
    when its end is final: blocked, a `cannot_run_here` of kind `missing_input` or `refused_command`, a cwd that is not
    there, a placeholder with no value, the job-start ownership re-check failed, or two time-outs;
  - one time-out is INCOMPLETE, tried again as an infrastructure failure; a second is RED, "timed out twice: last
    test <name>", when the plan declared the job's `time_limit_min`, else INCOMPLETE;
  - `cannot_run_here` of kind `missing_capability` moves the job to the next matching runner (place.move), which is
    no retry; with none left it is not run;
  - the run's `needs_you` gets each line it calls for, once per key: the re-check's "<folder> is no longer owned by
    the job's account; a person must look, it may be tampering", "<job> timed out twice; its plan declares no time
    limit", "<job> refused by the job: <reason>", "<job> (<owner>): CI broken on <runner>", "<runner> lists
    <capability>, but <job> found it missing: <reason>" and, for a blocking job not run, "<job> (<owner>) not placed:
    no runner has <gap>".
  - a job whose tests are read here (`json`, `junit`) has its flaky rerun in its job script (script.write's
    `rerun`: its `rerun_test`, else its whole command), and its verdict counts the rerun's answer (results.reruns);
  - a review job's failures get `base` from the last nightly (results.fill_base), and its baseline
    (results.baseline_ran), which a `selection: all` or `recorded` job is checked against;
  - a job that ends with its tests read adds its tests to the history and the tests that passed on rerun to the flake
    record; for nightly and weekly its entry gets `comparison` (results.compare); each failure gets its reproduce
    block in the entry's `reproduce` ({test: [line]}).
  The run's `ended` is set when no entry is waiting, queued or running, and then each backend releases what it
  staged for the run (`release`). The run's `pins` keep each environment's pins its jobs were submitted with; each
  try keeps its job `name` (the backend's name of it), which a needed job's staged output is found by.
- `repro_command(job, test, module="") -> argv`: the command that reruns TEST of MODULE: the job's `rerun_test` with
  `{test}` its name and `{module}` its module, else its whole command, as the plan writes it.
- `chain(jobs, name) -> [name]`: NAME and every job its `needs` name, again and again, in the order they run.
- `repro(old, test, context, now=None) -> run`: a new run (`new`) of CONTEXT that reruns TEST of run OLD: the job that
  failed or reran it, alone by its `rerun_test` (judged by its exit code), else its whole shard, after its `needs`
  chain, each on the runner it had in OLD, with OLD's commits and pins; `repro` names OLD, the test and the run of the
  job. ValueError when no job of OLD failed or reran TEST.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
from typing import Callable, NamedTuple

from .. import whole_file
from . import backends as backends_mod
from . import cases, envs, outcome, place, plans, results, script, settings

MINUTE_S = 60
RUNS = "runs"
RECORD = "run.json"
INDEX = "runs.jsonl"


def _now(now=None) -> dt.datetime:
    return now or dt.datetime.now(dt.timezone.utc)


def run_id(shas: dict, pr=None, now=None) -> str:
    """The run's id."""
    sha = shas.get("head") if pr is not None else shas.get("base")
    return f"{_now(now):%Y%m%dT%H%M%SZ}-{str(sha or '')[:8]}" + (
        f"-pr{pr}" if pr is not None else ""
    )


def _entry(job: dict, placement: dict, shard=None, shards=1) -> dict:
    return {
        "run": plans.run_name(job["name"], placement.get("target"), shard),
        "job": job["name"],
        "target": placement.get("target"),
        "shard": shard,
        "shards": shards,
        "runner": placement["runner"],
        "backend": placement.get("backend"),
        "blocking": bool(placement.get("blocking")),
        "tried": list(placement.get("tried") or [placement["runner"]]),
        "kind": job.get("kind"),
        "owner": job.get("owner") or "",
        "gate": job.get("gate"),
        "check": job.get("check") or plans.CONTEXT_CHECK,
        "audit": bool(job.get("audit")),
        "tier": job.get("tier") or "",
        "selection": job.get("selection"),
        "selection_reason": job.get("selection_reason") or "",
        "recorded_selection": (
            len(job.get("selected_tests") or [])
            if job.get("selection") == "recorded"
            else None
        ),
        "state": "waiting",
        "verdict": None,
        "tries": [],
        "retries": 0,
        "timeouts": 0,
    }


def new(
    context: dict,
    plan: dict,
    placements: list,
    not_placed: list,
    shas: dict,
    *,
    pr=None,
    draft: bool = False,
    now=None,
) -> dict:
    """The record of a new run of CONTEXT."""
    jobs = {j["name"]: j for j in (plans.job(j) for j in plan.get("jobs") or [])}
    entries = []
    for p in placements:
        job = jobs[p["job"]]
        shards = job.get("shards") or 1
        if isinstance(shards, dict) or int(shards) <= 1:
            entries.append(
                _entry(job, p, shards=shards if isinstance(shards, dict) else 1)
            )
            continue
        n = int(shards)
        entries += [_entry(job, p, shard=k, shards=n) for k in range(1, n + 1)]
    return {
        "id": run_id(shas, pr, now),
        "context": context["name"],
        "pr": pr,
        "shas": dict(shas),
        "started": _now(now).isoformat(timespec="seconds"),
        "ended": None,
        "draft": bool(draft),
        "bypass": None,
        "counted_runners": settings.counted_runners(context),
        "checks": plans.checks(list(jobs.values())),
        "not_placed": list(not_placed),
        "plan": {"exit_codes": plan.get("exit_codes"), "jobs": list(jobs.values())},
        "jobs": entries,
        "needs_you": [],
    }


def folder(store, rid: str) -> pathlib.Path:
    """The run's folder."""
    return envs.ledger_folder(store.dir) / RUNS / rid


def save(store, run: dict) -> None:
    """The run's record written whole; its index line the first time."""
    d = folder(store, run["id"])
    first = not (d / RECORD).exists()
    d.mkdir(parents=True, exist_ok=True)
    whole_file.write(
        d / RECORD, (json.dumps(run, indent=1, sort_keys=True) + "\n").encode(), 0o600
    )
    if first:
        line = {k: run[k] for k in ("id", "context", "pr", "shas", "started")}
        store.append_jsonl(f"{envs.ledger_folder(store.dir).name}/{INDEX}", [line])


def load(store, rid: str) -> dict:
    """The run's record."""
    return json.loads((folder(store, rid) / RECORD).read_text())


def index(store) -> list:
    """The index's lines, oldest first."""
    if not (envs.ledger_folder(store.dir) / INDEX).exists():
        return []
    return store.read_jsonl(
        f"{envs.ledger_folder(store.dir).name}/{INDEX}", lenient=True
    )


def backends_for(cfg, store, repo, work_root) -> dict:
    """Each backend of the settings, made of its type."""
    return {
        name: backends_mod.make(
            name,
            b,
            store=store,
            repo=repo,
            work_root=os.path.join(str(work_root), name),
        )
        for name, b in settings.backends(cfg).items()
    }


class StagingFailed(Exception):
    """The backend could not stage a job: an infrastructure failure, tried again."""


class Where(NamedTuple):
    context: dict
    runners: dict
    environments: dict
    views: list
    order: list
    blocking: list
    backends: dict
    pins: Callable
    store: object


def where(cfg, store, context_name: str, backends: dict, pins: Callable) -> Where:
    """What `advance` reads, from the settings."""
    ctx = settings.context(cfg, context_name)
    return Where(
        context=ctx,
        runners={r["name"]: r for r in settings.runners(cfg)},
        environments=settings.environments(cfg),
        views=place.views(cfg, ctx),
        order=place.candidates(ctx["runners"], ctx["blocking_runners"]),
        blocking=settings.counted_runners(ctx),
        backends=backends,
        pins=pins,
        store=store,
    )


# The pieces of a pass.


def _job(run: dict, name: str) -> dict:
    return next(j for j in run["plan"]["jobs"] if j["name"] == name)


def _of(run: dict, name: str, target) -> list:
    """The entries of job NAME that serve an entry for TARGET: those for the same target, else all."""
    mine = [e for e in run["jobs"] if e["job"] == name]
    same = [e for e in mine if e["target"] == target]
    return same or mine


def _final_outcome(entry: dict) -> str:
    if entry["state"] == "not_run":
        return "not run"
    return (entry.get("verdict") or {}).get("outcome") or ""


def _needs_you(run: dict, key: str, line: str) -> None:
    if all(n["key"] != key for n in run["needs_you"]):
        run["needs_you"].append({"key": key, "line": line})


def _end(entry: dict, verdict: dict, state: str = "done") -> None:
    entry["verdict"], entry["state"] = verdict, state


def _ready(run: dict, entry: dict, job: dict):
    """None to wait, "" to go, or why the entry is blocked."""
    for name in job.get("needs") or []:
        got = _of(run, name, entry["target"])
        if not got:
            return f"blocked by {name} (not placed)"
        if any(e["state"] in outcome.ACTIVE for e in got):
            return None
        for e in got:
            if _final_outcome(e) != outcome.GREEN:
                return f"blocked by {e['run']} ({_final_outcome(e)})"
    for name in job.get("after") or []:
        if any(e["state"] in outcome.ACTIVE for e in _of(run, name, entry["target"])):
            return None
    return ""


def _try_folder(entry: dict) -> str:
    return (entry["tries"][-1] or {}).get("folder") or ""


def _outputs(run: dict, name: str, target) -> list:
    """The collected output folders of job NAME's entries: [(shard folder, path, the try's job name)]."""
    out = []
    for e in _of(run, name, target):
        if e["tries"]:
            sub = str(e["shard"]) if e["shard"] else ""
            last = e["tries"][-1] or {}
            out.append((sub, os.path.join(_try_folder(e), "output"), last.get("name")))
    return out


def _split_shards(run: dict, entry: dict, job: dict, w: Where) -> str:
    """ENTRY split into the shards its needed job's output counts; why not, else ""."""
    spec = (entry["shards"] or {}).get("from_output") or {}
    source = spec.get("job")
    runner = w.runners.get(entry["runner"]) or {}
    labels = {f"label:{k}": str(v) for k, v in (runner.get("labels") or {}).items()}
    try:
        rel = plans.expand(
            str(spec.get("file") or ""), {"accelerator": entry["target"], **labels}
        )
        key = plans.expand(
            str(spec.get("count") or ""), {"accelerator": entry["target"], **labels}
        )
        found = [p for _, p, _ in _outputs(run, source, entry["target"])]
        with open(os.path.join(found[0], rel), encoding="utf-8") as f:
            n = plans.count_at(json.load(f), key)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return f"shard count unreadable from {source}"
    at = run["jobs"].index(entry)
    placement = {
        k: entry[k] for k in ("target", "runner", "backend", "blocking", "tried")
    }
    run["jobs"][at : at + 1] = [
        _entry(job, placement, shard=k, shards=n) for k in range(1, n + 1)
    ]
    return ""


def _uses(job: dict, name: str) -> bool:
    text = json.dumps([job.get("command"), job.get("cwd"), job.get("env")])
    return "{" + name + "}" in text


def _spec(run: dict, entry: dict, job: dict, w: Where, backend) -> dict:
    """The submission of ENTRY's next try; ValueError for a placeholder with no value."""
    runner = w.runners.get(entry["runner"]) or {}
    env_name = runner.get("environment")
    components = w.environments.get(env_name) or []
    pins = dict(w.pins(env_name) or {}) if env_name else {}
    prepared = {
        str(c.get("name")): backend.prepared(c, pins.get(str(c.get("name"))))
        for c in components
    }
    where_paths = envs.component_paths(components, prepared)
    storage_settings = backend.settings.get("storage") or {}
    allow = bool(storage_settings.get("allow_writable_parents"))
    desc = backend.describe()
    check_input = envs.check_input(
        job,
        components,
        paths=where_paths,
        pins=pins,
        storage=(desc.get("storage") or []) if allow else (),
        recheck=allow,
    )
    needed = list(job.get("needs") or []) + list(job.get("after") or [])
    try:
        staged = backend.stage(
            {"run_id": run["id"], "shas": run["shas"]},
            {
                "base_tree": _uses(job, "base_tree"),
                "outputs": {n: _outputs(run, n, entry["target"]) for n in needed},
            },
        )
    except (OSError, ValueError) as exc:
        raise StagingFailed(str(exc)) from exc
    if staged.get("merge"):
        run["shas"]["merge"] = staged["merge"]
    values = {
        "tree": staged["tree"],
        "base_tree": staged.get("base_tree"),
        "base_ref": run["shas"].get("base"),
        "shard": str(entry["shard"] or 1),
        "shards": str(entry["shards"] if isinstance(entry["shards"], int) else 1),
        "runner": entry["runner"],
        "accelerator": entry["target"] or runner.get("accelerator"),
    }
    values.update(
        {f"output_of:{n}": p for n, p in (staged.get("outputs") or {}).items()}
    )
    values.update(
        {f"label:{k}": str(v) for k, v in (runner.get("labels") or {}).items()}
    )
    values.update(
        {
            f"resource:{k}": p
            for k, p in envs.resource_paths(components, where_paths).items()
        }
    )
    pieces = [
        script.activation(c, where_paths.get(str(c.get("name"))), staged["tree"])
        for c in components
    ]
    limit_min = plans.time_limit_min(job, desc.get("max_job_minutes"))
    k = len(entry["tries"]) + 1
    if env_name:
        run.setdefault("pins", {})[env_name] = pins
    return {
        "run": entry["run"],
        "name": f"{run['id']}.{entry['run']}.{k}",
        "runner": entry["runner"],
        "argv": [plans.expand(str(a), values) for a in job.get("command") or []],
        "cwd": plans.expand(str(job.get("cwd") or "{tree}"), values),
        "env": {
            str(k_): plans.expand(str(v), values)
            for k_, v in (job.get("env") or {}).items()
        },
        "pieces": pieces,
        "limit_s": limit_min * MINUTE_S,
        "grace_s": script.GRACE_S,
        "recheck": bool(check_input.get("recheck")),
        "diagnose": None,
        "rerun": _rerun(job, values),
        "artifacts": [plans.inside(p) for p in job.get("artifacts") or []],
        "check_input": check_input,
        "staged": staged,
        "dest": str(folder(w.store, run["id"]) / "jobs" / entry["run"] / f"try-{k}"),
    }


def _rerun(job: dict, values: dict):
    """The flaky rerun of a job whose tests are read here: by its `rerun_test`, else its whole command."""
    how = job.get("results") or "exit"
    if how not in ("json", "junit"):
        return None
    keep = {p: "{" + p + "}" for p in script.RERUN_PLACEHOLDERS}
    rerun_test = job.get("rerun_test")
    return {
        "results": how,
        "argv": (
            [plans.expand(str(a), {**values, **keep}) for a in rerun_test]
            if rerun_test
            else None
        ),
    }


def repro_command(job: dict, test: str, module: str = "") -> list:
    """The command that reruns TEST of JOB, as its plan writes it."""
    if job.get("rerun_test"):
        return [
            str(a).replace("{test}", test).replace("{module}", module)
            for a in job["rerun_test"]
        ]
    return [str(a) for a in job.get("command") or []]


def chain(jobs: list, name: str) -> list:
    """NAME and every job its `needs` name, again and again, in the order they run."""
    by = {j["name"]: j for j in jobs}
    want, todo = set(), [name]
    while todo:
        n = todo.pop()
        if n in want or n not in by:
            continue
        want.add(n)
        todo += list(by[n].get("needs") or [])
    return [n for n in plans.order(jobs) if n in want]


def _named_in(entry: dict, test: str) -> bool:
    v = entry.get("verdict") or {}
    names = [t.get("test") for t in v.get("failures") or []]
    return test in names + list(v.get("passed_on_rerun") or []) + list(
        v.get("also_fail_on_base") or []
    )


def _module_of(entry: dict, test: str) -> str:
    v = entry.get("verdict") or {}
    return next(
        (cases.key(t)[0] for t in v.get("failures") or [] if t.get("test") == test), ""
    )


def repro(old: dict, test: str, context: dict, now=None) -> dict:
    """A new run of OLD's job that ran TEST: the test alone, or its shard, with the job's `needs` chain."""
    entry = next((e for e in old["jobs"] if _named_in(e, test)), None)
    if entry is None:
        raise ValueError(f"no job of run {old['id']} failed or reran {test}")
    jobs = {j["name"]: j for j in old["plan"]["jobs"]}
    job = dict(jobs[entry["job"]])
    alone = bool(job.get("rerun_test"))
    if alone:
        job.update(
            command=repro_command(job, test, _module_of(entry, test)),
            shards=1,
            results="exit",
            rerun_test=None,
        )
    names = chain(old["plan"]["jobs"], entry["job"])
    placements = []
    for n in names:
        e = entry if n == entry["job"] else _of(old, n, entry["target"])[0]
        placements.append(
            {
                "job": n,
                "target": e["target"],
                "runner": e["runner"],
                "backend": e["backend"],
                "blocking": e["blocking"],
                "tried": [e["runner"]],
            }
        )
    plan = {
        "exit_codes": old["plan"].get("exit_codes"),
        "jobs": [job if n == entry["job"] else jobs[n] for n in names],
    }
    run = new(context, plan, placements, [], old["shas"], pr=old.get("pr"), now=now)
    if not alone and entry["shard"]:
        run["jobs"] = [
            e
            for e in run["jobs"]
            if e["job"] != entry["job"] or e["shard"] == entry["shard"]
        ]
    run["repro"] = {"of": old["id"], "test": test, "job_run": entry["run"]}
    run["pins"] = dict(old.get("pins") or {})
    return run


def _submit(run: dict, entry: dict, job: dict, w: Where) -> str:
    backend = w.backends.get(entry["backend"])
    if backend is None:
        _end(
            entry,
            outcome.plain(outcome.INCOMPLETE, f"no backend {entry['backend']} here"),
        )
        return f"{entry['run']}: INCOMPLETE, no backend {entry['backend']} here"
    try:
        spec = _spec(run, entry, job, w, backend)
    except StagingFailed as exc:
        why = f"staging failed: {exc}"
        return _ended_try(
            run, entry, w, outcome.plain(outcome.INCOMPLETE, why), False, None
        )
    except ValueError as exc:
        return _ended_try(
            run, entry, w, outcome.plain(outcome.INCOMPLETE, str(exc)), True, None
        )
    avoid = [t["node"] for t in entry["tries"] if t.get("node")]
    handle = backend.submit(spec, avoid=avoid)
    if handle is None:
        return ""
    entry["tries"].append(
        {
            "n": len(entry["tries"]) + 1,
            "runner": entry["runner"],
            "backend": entry["backend"],
            "handle": handle,
            "name": spec["name"],
            "folder": spec["dest"],
            "node": None,
            "verdict": None,
        }
    )
    entry["state"] = "running"
    return f"{entry['run']}: submitted to {entry['runner']}"


def _recorded(run, entry, job, found, verdict, reruns, past, w: Where) -> None:
    """A job's tests read: the history and flake lines, the comparison and each failure's reproduce block."""
    tests = found.get("tests") or []
    lines = results.history_lines(run, entry, tests, verdict, reruns)
    if settings.CONTEXTS.get(run["context"]) != "pull_request":
        earlier = [ln for ln in past if ln.get("run") != run["id"]]
        entry["comparison"] = results.compare(lines, earlier)
    results.record(w.store, results.HISTORY, lines)
    results.record(
        w.store, results.FLAKES, results.flake_lines(run, entry, tests, verdict)
    )
    env_name = (w.runners.get(entry["runner"]) or {}).get("environment")
    pins = (run.get("pins") or {}).get(env_name) or {}
    entry["reproduce"] = {
        t.get("test"): results.reproduce(
            run,
            entry,
            t,
            repro_command(job, str(t.get("test")), cases.key(t)[0]),
            pins,
            found.get("steps"),
        )
        for t in verdict.get("failures") or []
    }


def _judged(run: dict, entry: dict, job: dict, folder_: str, lost: bool, w: Where):
    """(verdict, final) of the try whose collected folder is FOLDER_."""
    rec = script.read_record(os.path.join(folder_, "record"))
    table = plans.exit_table(run["plan"], job)
    plain = outcome.plain
    recheck = rec["recheck"]
    if recheck and recheck.get("verdict") != "ok":
        why = recheck.get("reason") or "the ownership re-check failed"
        _needs_you(
            run, f"recheck:{why}", f"{why}; a person must look, it may be tampering"
        )
        return plain(outcome.INCOMPLETE, why), True
    if rec["activation_failed"]:
        return (
            plain(outcome.INCOMPLETE, f"activation failed: {rec['activation_failed']}"),
            False,
        )
    if rec["cwd_missing"]:
        return plain(outcome.INCOMPLETE, f"cwd missing: {rec['cwd_missing']}"), True
    if rec["timed_out"]:
        entry["timeouts"] += 1
        last = rec["last_test"] or "unknown"
        if entry["timeouts"] < 2:
            return (
                outcome.judge(job, table, killed=f"timed out: last test {last}"),
                False,
            )
        if job.get("time_limit_min"):
            return plain(outcome.RED, f"timed out twice: last test {last}"), True
        _needs_you(
            run,
            f"timeout:{entry['run']}",
            f"{entry['run']} timed out twice; its plan declares no time limit",
        )
        return plain(outcome.INCOMPLETE, f"timed out twice: last test {last}"), True
    if rec["phase"] == "preflight" and rec["preflight"] is None and not lost:
        return plain(outcome.INCOMPLETE, "preflight broken: it gave no answer"), False
    if rec["preflight"] and rec["preflight"].get("verdict") != "ok":
        return outcome.judge(job, table, preflight=rec["preflight"]), False
    if lost or rec["rc"] is None:
        return outcome.judge(job, table, killed="node lost"), False
    found, problem = results.read(job, os.path.join(folder_, "output"))
    reruns = results.reruns(job, os.path.join(folder_, "record"))
    past = results.history(w.store) if found else []
    if found and settings.CONTEXTS.get(run["context"]) == "pull_request":
        results.fill_base(
            found.get("tests"), past, entry["runner"], entry["target"], entry["tier"]
        )
    verdict = outcome.judge(
        job,
        table,
        exit_code=rec["rc"],
        preflight=rec["preflight"],
        results=found,
        results_problem=problem,
        reruns=reruns,
        baseline_ran=(
            results.baseline_ran(
                past, run["context"], entry["run"], entry["target"], entry["tier"]
            )
            if found
            else None
        ),
    )
    if found and verdict["outcome"] not in (
        outcome.INCOMPLETE,
        outcome.CANNOT_RUN_HERE,
    ):
        _recorded(run, entry, job, found, verdict, reruns, past, w)
    return verdict, False


def _ended_try(
    run: dict, entry: dict, w: Where, verdict: dict, final: bool, node
) -> str:
    """ENTRY's try ended with VERDICT: done, tried again, moved or not run."""
    if entry["tries"]:
        entry["tries"][-1].update(verdict=verdict, node=node)
    job = _job(run, entry["job"])
    block = verdict.get("cannot_run_here")
    word = verdict["outcome"]
    if block is not None and word == outcome.CANNOT_RUN_HERE:
        return _moved(run, entry, job, w, verdict, block)
    if block is not None and word == outcome.INCOMPLETE:
        final = True
        if block.get("kind") == "missing_input":
            src = [e for e in run["jobs"] if e["job"] == block.get("job")]
            bad = [e for e in src if _final_outcome(e) != outcome.GREEN]
            if bad:
                verdict = outcome.plain(
                    outcome.INCOMPLETE,
                    f"blocked by {bad[0]['run']} ({_final_outcome(bad[0])})",
                    block,
                )
        else:
            _needs_you(
                run,
                f"refused:{entry['run']}",
                f"{entry['run']} {outcome.cannot_run_here(block)[1]}",
            )
    if word == outcome.CI_BROKEN:
        _needs_you(
            run,
            f"broken:{entry['run']}",
            f"{entry['run']} ({entry['owner']}): CI broken on {entry['runner']}",
        )
    retries = int(w.context.get("infra_retries") or 0)
    if word == outcome.INCOMPLETE and not final and entry["retries"] < retries:
        entry["retries"] += 1
        entry["state"] = "waiting"
        return (
            f"{entry['run']}: INCOMPLETE ({'; '.join(verdict['reasons'])}), tried again"
        )
    _end(entry, verdict)
    return f"{entry['run']}: {word}" + (
        f" ({'; '.join(verdict['reasons'])})" if verdict["reasons"] else ""
    )


def _moved(run, entry, job, w: Where, verdict, block) -> str:
    """A `missing_capability` end: the job moved, or not run."""
    missing = list(block.get("missing") or []) or ["something"]
    _needs_you(
        run,
        f"claim:{entry['runner']}:{missing[0]}",
        f"{entry['runner']} lists {missing[0]}, but {entry['run']} found it missing: "
        f"{block.get('reason') or 'no reason given'}",
    )
    placement = {
        k: entry[k]
        for k in ("run", "job", "target", "runner", "backend", "blocking", "tried")
    }
    named = list(job.get("needs") or []) + list(job.get("after") or [])
    backends = sorted(
        {e["backend"] for n in named for e in _of(run, n, entry["target"])}
    )
    p = place.move(job, placement, w.views, w.order, w.blocking, backends)
    if p is None:
        _end(entry, verdict, "not_run")
        if entry["blocking"] and entry["gate"] == "blocking":
            _needs_you(
                run,
                f"not_placed:{entry['run']}",
                f"{entry['run']} ({entry['owner']}) not placed: no runner has {', '.join(missing)}",
            )
        return f"{entry['run']}: not run, no runner left that has {', '.join(missing)}"
    entry.update({k: p[k] for k in ("runner", "backend", "blocking", "tried")})
    entry["state"] = "waiting"
    return f"{entry['run']}: moved to {p['runner']} ({', '.join(missing)} missing)"


def _poll(run: dict, entry: dict, w: Where) -> str:
    t = entry["tries"][-1]
    backend = w.backends.get(t["backend"])
    if backend is None:
        return ""
    state = backend.poll([t["handle"]])[0]
    if state["state"] != "done":
        entry["state"] = "running" if state["state"] == "running" else "queued"
        return ""
    got = backend.collect(t["handle"])
    t["folder"] = got
    job = _job(run, entry["job"])
    verdict, final = _judged(run, entry, job, got, bool(state.get("lost")), w)
    return _ended_try(run, entry, w, verdict, final, state.get("node"))


def advance(run: dict, w: Where) -> list:
    """One pass over the run's entries; what it did."""
    lines = []
    i = 0
    while i < len(run["jobs"]):
        entry = run["jobs"][i]
        i += 1
        job = _job(run, entry["job"])
        if entry["state"] in ("queued", "running"):
            lines.append(_poll(run, entry, w))
            continue
        if entry["state"] != "waiting":
            continue
        why = _ready(run, entry, job)
        if why is None:
            continue
        if why:
            _end(entry, outcome.plain(outcome.INCOMPLETE, why))
            lines.append(f"{entry['run']}: INCOMPLETE ({why})")
            continue
        if isinstance(entry["shards"], dict):
            why = _split_shards(run, entry, job, w)
            if why:
                _end(entry, outcome.plain(outcome.INCOMPLETE, why))
                lines.append(f"{entry['run']}: INCOMPLETE ({why})")
                continue
            i -= 1
            continue
        lines.append(_submit(run, entry, job, w))
    if not any(e["state"] in outcome.ACTIVE for e in run["jobs"]) and not run["ended"]:
        run["ended"] = _now().isoformat(timespec="seconds")
        for backend in w.backends.values():
            backend.release(run["id"])
    return [ln for ln in lines if ln]
