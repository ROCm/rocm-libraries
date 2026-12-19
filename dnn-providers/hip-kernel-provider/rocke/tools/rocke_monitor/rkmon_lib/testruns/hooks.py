# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hooks: their references, how a slot hook runs (plan, classify, parse), and the plan of a context as `rk tests plan`
shows it.

A hook is a command with one JSON input file and one JSON output file: `<hook> <point> --input <file> --out <file>`.
- FORMS: where a reference's file is read: `package:<path>` (the monitor package), `repo:<path>` (the watched repo at
  the base commit, so a PR can't change how it is tested), `deploy:<path>` (the deployment's hooks folder).
- SECONDS: each slot point's time limit (plan, classify, parse: 120; preflight: 60). NOTHING_HERE: the plan's exit
  77, "nothing in this context can run on these runners".
- `reference(ref) -> (form, path)`: REF split; ValueError when its form is unknown or its path is not relative or
  holds `..`.
- `locate(ref, package_root, base_tree, deploy_folder=None) -> path`: the hook's file. ValueError for a `deploy:` hook
  with no deploy folder, or a file that is not there.
- `argv(path, point, src, out, python) -> [arg]`: the hook's command: a `.py` file with PYTHON, a `.sh` file with
  bash, any other file as itself (it must be executable).
- `invoke(point, ref, doc, *, package_root, base_tree, deploy_folder=None, python, slot=prcode.Slot, attempts=2)
  -> Hooked`: the hook run as PR code in a slot of its own, its current folder the slot's empty home, DOC (the input,
  stamped with its format) handed to it as a file, a `deploy:` hook's file handed the same way (the others are read
  where they are, in the package or the base tree), its output read back through the result reader and checked as
  its point's format (a parse hook's may be a results file or a refusal). Hooked: `doc` (the output, or None),
  `code` (the hook's last exit code), `problem` ("" when it ran well; else "hook failed: <point>" with why),
  `nothing_here` (a plan hook's exit 77, never retried). Any other failure is retried once (ATTEMPTS).
- `plan_input(cfg, context, *, runners, shas, trees, changed_files, pr=None, base_age_days=None, since_sha=None,
  audit=False, max_job_minutes=None) -> dict`: the plan hook's input for CONTEXT (settings.context): its runners as
  place.runner_view shows them (with no `backend`), its `plan_options` as `options`.
- `plan(cfg, context, *, runners, plan_input, **where) -> dict`: the plan hook of CONTEXT run (`invoke`), its plan
  checked (plans.refusals) and placed (place.place on the context's candidates): {plan, problem, nothing_here,
  refused, placements, not_placed}. PROBLEM is "" when the plan stands; else the run is INCOMPLETE with it.
"""

from __future__ import annotations

import json
import os
import posixpath
import tempfile
from typing import NamedTuple

from .. import prcode
from . import formats, place, plans, settings

FORMS = ("package", "repo", "deploy")
SECONDS = {"plan": 120, "classify": 120, "parse": 120, "preflight": 60}
NOTHING_HERE = 77
SLOT_POINTS = ("plan", "classify", "parse")


class Hooked(NamedTuple):
    doc: dict | None
    code: int
    problem: str
    nothing_here: bool = False


def reference(ref: str) -> tuple[str, str]:
    """REF split into its form and its relative path."""
    form, sep, path = str(ref or "").partition(":")
    if not sep or form not in FORMS:
        raise ValueError(
            f"{ref!r}: a hook reference is package:, repo: or deploy: and a path"
        )
    norm = posixpath.normpath(path) if path else ""
    if (
        not path
        or path.startswith("/")
        or norm == ".."
        or norm.startswith("../")
        or "/../" in f"/{path}/"
    ):
        raise ValueError(f"{ref!r}: the path must be relative, with no ..")
    return form, norm


def locate(ref: str, package_root, base_tree, deploy_folder=None) -> str:
    """The hook's file."""
    form, path = reference(ref)
    root = {"package": package_root, "repo": base_tree, "deploy": deploy_folder}[form]
    if not root:
        raise ValueError(f"{ref}: no {form} folder here")
    full = os.path.join(str(root), path)
    if not os.path.isfile(full):
        raise ValueError(f"{ref}: no such file")
    return full


def argv(path: str, point: str, src: str, out: str, python: str) -> list:
    """The hook's command."""
    tail = [point, "--input", src, "--out", out]
    if path.endswith(".py"):
        return [python, path, *tail]
    if path.endswith(".sh"):
        return ["bash", path, *tail]
    return [path, *tail]


def _output_format(point: str, doc) -> str:
    if (
        point == "parse"
        and isinstance(doc, dict)
        and doc.get("format") == "testruns.results"
    ):
        return "testruns.results"
    return f"testruns.{point}"


def _once(point, path, doc, python, slot, given: bool) -> Hooked:
    with tempfile.TemporaryDirectory(prefix="rk-hook-") as scratch:
        src = os.path.join(scratch, f"{point}_input.json")
        with open(src, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        with slot() as s:
            inp = s.give(src, f"{point}_input.json")
            run_path = path
            if (
                given
            ):  # a deploy: hook is handed to the job as a file, as its runner can't read the deploy folder
                run_path = s.give(path, os.path.basename(path))
                os.chmod(run_path, 0o755)
            out = os.path.join(s.out, f"{point}.json")
            p = s.run(argv(run_path, point, inp, out, python), timeout=SECONDS[point])
            if p.returncode == NOTHING_HERE and point == "plan":
                return Hooked(None, p.returncode, "", True)
            if p.returncode != 0:
                tail = (p.stderr or "").strip().splitlines()[-1:] or [
                    f"exit {p.returncode}"
                ]
                return Hooked(None, p.returncode, f"hook failed: {point} ({tail[0]})")
            try:
                got = s.read_json(f"{point}.json")
            except (OSError, ValueError) as exc:
                return Hooked(None, 0, f"hook failed: {point} (its output: {exc})")
    problems = formats.check(got, _output_format(point, got))
    if problems:
        return Hooked(None, 0, f"hook failed: {point} (its output: {problems[0]})")
    return Hooked(got, 0, "")


def invoke(
    point: str,
    ref: str,
    doc: dict,
    *,
    package_root,
    base_tree,
    deploy_folder=None,
    python: str,
    slot=prcode.Slot,
    attempts: int = 2,
) -> Hooked:
    """The slot hook REF run at POINT on DOC; see the module's docstring."""
    if point not in SLOT_POINTS:
        raise ValueError(f"{point} is no slot hook point")
    try:
        path = locate(ref, package_root, base_tree, deploy_folder)
    except ValueError as exc:
        return Hooked(None, 127, f"hook failed: {point} ({exc})")
    given = reference(ref)[0] == "deploy"
    hooked = Hooked(None, 0, f"hook failed: {point}")
    for _ in range(attempts):
        hooked = _once(point, path, doc, python, slot, given)
        if hooked.nothing_here or not hooked.problem:
            return hooked
    return hooked


def plan_input(
    cfg,
    context: dict,
    *,
    runners: list,
    shas: dict,
    trees: dict,
    changed_files: list,
    pr=None,
    base_age_days=None,
    since_sha=None,
    audit: bool = False,
    max_job_minutes=None,
) -> dict:
    """The plan hook's input for CONTEXT."""
    shown = [{k: v for k, v in r.items() if k != "backend"} for r in runners]
    return formats.stamped(
        "testruns.plan_input",
        {
            "context": context["name"],
            "context_kind": context["kind"],
            "repository": str(cfg.get("repo") or "") if isinstance(cfg, dict) else "",
            "base_branch": shas.get("base_branch"),
            "base_sha": shas.get("base"),
            "head_sha": shas.get("head"),
            "merge_sha": shas.get("merge"),
            "pr": pr,
            "base_age_days": base_age_days,
            "tree": trees.get("tree"),
            "base_tree": trees.get("base_tree"),
            "changed_files": list(changed_files),
            "since_sha": since_sha,
            "runners": shown,
            "overrides": {"tier_at_least": None, "added_runners": []},
            "options": dict(context.get("plan_options") or {}),
            "audit": bool(audit),
            "limits": {"max_job_minutes": max_job_minutes},
        },
    )


def plan(cfg, context: dict, *, runners: list, plan_input: dict, **where) -> dict:
    """The plan of CONTEXT: run, checked and placed."""
    out = {
        "plan": None,
        "problem": "",
        "nothing_here": False,
        "refused": [],
        "placements": [],
        "not_placed": [],
    }
    ref = settings.hook(cfg, "plan", context["name"])
    if not ref:
        out["problem"] = (
            f"no plan hook: set features.test_runs.hooks.plan or contexts.{context['name']}.plan"
        )
        return out
    hooked = invoke("plan", ref, plan_input, **where)
    if hooked.nothing_here:
        return dict(
            out,
            nothing_here=True,
            problem="nothing in this context can run on these runners",
        )
    if hooked.problem:
        return dict(out, problem=hooked.problem)
    refused = plans.refusals(hooked.doc, plan_input)
    if refused:
        return dict(
            out, plan=hooked.doc, refused=refused, problem=f"plan refused: {refused[0]}"
        )
    jobs = [plans.job(j) for j in hooked.doc.get("jobs") or []]
    order = place.candidates(context["runners"], context["blocking_runners"])
    blocking = settings.counted_runners(context)
    placements, not_placed = place.place(jobs, runners, order, blocking)
    for gap in hooked.doc.get("not_placed") or []:
        not_placed.append(dict(gap, run=gap.get("job"), check=plans.CONTEXT_CHECK))
    return dict(out, plan=hooked.doc, placements=placements, not_placed=not_placed)
