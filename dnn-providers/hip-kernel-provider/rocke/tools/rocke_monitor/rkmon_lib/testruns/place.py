# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Placement: a job's requirements matched to runners' capabilities, fan-out by target, the jobs not placed, and the
moves of a job that can't run here.

- `runner_view(runner, components, blocking) -> dict`: a runner as the plan hook sees it (`name`, `accelerator`,
  `devices`, `blocking`, `labels`, `capabilities`: its environment's `os`, `programs`, `python_modules`, `resources`
  as [{name, owner}] and `exclusive_machine`), with its `backend` beside, which the plan input leaves out.
- `views(cfg, context) -> [runner]`: the context's runners (settings.context) as runner_view shows them, in its order,
  each with its environment's components and whether the context counts it.
- `missing(job, runner, backends=(), target=None) -> [what]`: what RUNNER (a runner_view) lacks for JOB (plans.job; for
  TARGET, one of its targets), one word each, empty when it matches: `os:<os>`, `program:<name>`,
  `python_module:<name>`, `resource:<name>` (with ` at <level>` when the job asks for one: `administrator` serves
  `account`, never the reverse), `accelerator:<targets>` (a job with an accelerator needs one of its targets),
  `devices:<n>`, `cpu` (a job without an accelerator goes only to a CPU runner), `exclusive_machine`, `backend:<name>`
  (a job with `needs` or `after` goes only to the backend of the jobs it names, BACKENDS).
- `candidates(context_runners, blocking, added=()) -> [name]`: the runners a context may place on, blocking ones
  first, then the rest in the context's order, then those a label override adds (never blocking).
- `place(jobs, runners, order_names, blocking) -> (placements, not_placed)`: every job of a plan (plans.job, in
  plans.order) placed: one placement per target, `{run, job, target, runner, backend, blocking, tried}`, on the
  runner the job names when it matches, else on the first matching runner of ORDER_NAMES (`candidates`); a job no
  runner takes is not placed, `{job, run, check, gate, owner, why}` with `why` "no runner has: <what>" (what the
  nearest runner lacks) or "<runner> lacks: <what>" for a job that names its runner.
- `move(job, placement, runners, order_names, blocking=(), backends=()) -> placement | None`: a job that ended
  `cannot_run_here` of kind `missing_capability` moved to the next matching runner of ORDER_NAMES it hasn't tried in
  this run (its `tried` grows); None when none is left: the job is planned, not run.
"""

from __future__ import annotations

from . import envs, plans, settings

LEVEL_SERVES = {
    "administrator": ("administrator",),
    "account": ("administrator", "account"),
}


def runner_view(runner: dict, components: list, blocking: bool) -> dict:
    """RUNNER (settings.runners) as the plan hook sees it, with its backend."""
    caps = envs.capabilities(components)
    return {
        "name": runner["name"],
        "backend": runner.get("backend"),
        "accelerator": runner.get("accelerator"),
        "devices": runner.get("devices") or 0,
        "blocking": bool(blocking),
        "labels": dict(runner.get("labels") or {}),
        "capabilities": {
            "os": caps["os"],
            "programs": caps["programs"],
            "python_modules": caps["python_modules"],
            "resources": [
                {"name": n, "owner": lvl} for n, lvl in caps["resources"].items()
            ],
            "exclusive_machine": bool(runner.get("exclusive_machine")),
        },
    }


def views(cfg, context: dict) -> list:
    """The context's runners as placement sees them."""
    comps = settings.environments(cfg)
    counted = set(settings.counted_runners(context))
    by_name = {r["name"]: r for r in settings.runners(cfg)}
    return [
        runner_view(
            by_name[n], comps.get(by_name[n].get("environment"), []), n in counted
        )
        for n in context["runners"]
        if n in by_name
    ]


def _targets(job: dict) -> list:
    acc = (job.get("requirements") or {}).get("accelerator") or {}
    return list(acc.get("targets") or []) or [None]


def missing(job: dict, runner: dict, backends=(), target=None) -> list:
    """What RUNNER lacks for JOB (for TARGET, one of the job's)."""
    req = job.get("requirements") or {}
    caps = runner.get("capabilities") or {}
    out = []
    if req.get("os") and req["os"] != caps.get("os"):
        out.append(f"os:{req['os']}")
    for key, word in (("programs", "program"), ("python_modules", "python_module")):
        have = set(caps.get(key) or [])
        out += [f"{word}:{p}" for p in req.get(key) or [] if p not in have]
    have = {r["name"]: r.get("owner") for r in caps.get("resources") or []}
    for r in req.get("resources") or []:
        r = r if isinstance(r, dict) else {"name": r}
        level = r.get("owner")
        if r["name"] not in have:
            out.append(f"resource:{r['name']}" + (f" at {level}" if level else ""))
        elif level and have[r["name"]] not in LEVEL_SERVES.get(level, ()):
            out.append(f"resource:{r['name']} at {level}")
    acc = req.get("accelerator")
    if acc:
        targets = [target] if target else list(acc.get("targets") or [])
        if runner.get("accelerator") not in targets:
            out.append("accelerator:" + ",".join(str(t) for t in targets))
        elif (runner.get("devices") or 0) < int(acc.get("devices") or 1):
            out.append(f"devices:{int(acc.get('devices') or 1)}")
    elif runner.get("accelerator"):
        out.append("cpu")
    if req.get("exclusive_machine") and not caps.get("exclusive_machine"):
        out.append("exclusive_machine")
    for b in backends:
        if runner.get("backend") != b:
            out.append(f"backend:{b}")
    return out


def candidates(context_runners: list, blocking: list, added=()) -> list:
    """The runners a context may place on, in the order placement tries them."""
    first = [r for r in context_runners if r in blocking]
    rest = [r for r in context_runners if r not in blocking]
    return first + rest + [r for r in added if r not in context_runners]


def _backends(job: dict, placed: dict) -> list:
    out = []
    for name in list(job.get("needs") or []) + list(job.get("after") or []):
        for p in placed.get(name, []):
            if p["backend"] not in out:
                out.append(p["backend"])
    return out


def _choose(job, target, runners, order_names, backends, tried=()):
    """The first runner that takes JOB for TARGET, and what the nearest one lacks."""
    by_name = {r["name"]: r for r in runners}
    named = (job.get("requirements") or {}).get("runner")
    pool = [named] if named else [n for n in order_names if n not in tried]
    nearest = None
    for name in pool:
        r = by_name.get(name)
        if r is None:
            nearest = nearest or ["runner:" + str(name)]
            continue
        lack = missing(job, r, backends, target)
        if not lack:
            return r, []
        if nearest is None or len(lack) < len(nearest):
            nearest = lack
    return None, nearest or ["a runner in this context"]


def place(jobs: list, runners: list, order_names: list, blocking: list):
    """Every job placed per target, and the jobs not placed."""
    by_job = {j["name"]: j for j in jobs}
    placed: dict = {}
    placements, not_placed = [], []
    for name in plans.order(jobs):
        job = by_job[name]
        backends = _backends(job, placed)
        for target in _targets(job):
            run = plans.run_name(name, target)
            runner, lack = _choose(job, target, runners, order_names, backends)
            if runner is None:
                named = (job.get("requirements") or {}).get("runner")
                why = f"{named} lacks: " if named else "no runner has: "
                not_placed.append(
                    {
                        "job": name,
                        "run": run,
                        "check": job.get("check") or plans.CONTEXT_CHECK,
                        "gate": job.get("gate"),
                        "owner": job.get("owner"),
                        "why": why + ", ".join(lack),
                    }
                )
                continue
            p = {
                "run": run,
                "job": name,
                "target": target,
                "runner": runner["name"],
                "backend": runner.get("backend"),
                "blocking": runner["name"] in blocking,
                "tried": [runner["name"]],
            }
            placed.setdefault(name, []).append(p)
            placements.append(p)
    return placements, not_placed


def move(
    job: dict,
    placement: dict,
    runners: list,
    order_names: list,
    blocking=(),
    backends=(),
):
    """JOB moved to the next matching runner it hasn't tried; None when none is left."""
    if (job.get("requirements") or {}).get("runner"):
        return None
    runner, _ = _choose(
        job,
        placement["target"],
        runners,
        order_names,
        list(backends),
        placement["tried"],
    )
    if runner is None:
        return None
    return dict(
        placement,
        runner=runner["name"],
        backend=runner.get("backend"),
        blocking=runner["name"] in blocking,
        tried=placement["tried"] + [runner["name"]],
    )
