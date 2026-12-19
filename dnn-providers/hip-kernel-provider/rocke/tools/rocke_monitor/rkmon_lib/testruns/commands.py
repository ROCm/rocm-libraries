# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`rk tests <verb>`: the test runs' commands. Off unless the settings turn the feature on (settings.enabled): then
every verb says so and does nothing (features.EXIT_OFF).

- VERBS: each verb -> the words its arguments take (rk's help names them).
- `main(args, cfg, store, **seams) -> int`: one verb run, its lines printed; exit 0 when done, 4 when refused
  (REFUSED: <why>). Seams: `slot`, `package_root`, `deploy_folder` (the plan hook's; `deploy_hooks()` by default),
  `backends` (repro's; by default each backend of the settings, the `local` one's work under the scratch folder's
  `testruns`) and `sleep`.
- `deploy_hooks(environ=None) -> path | None`: the folder `deploy:` hooks are read from: the one your confirmed deploy
  settings are delivered to (runtime_config.SETTINGS_DIR), while they are delivered here (runtime_config.delivered,
  ENVIRON the process's by default); None elsewhere.
- `plan_lines(cfg, context, pr, *, repo, package_root, deploy_folder, python, slot, scratch) -> (code, lines)`: the
  plan of CONTEXT as its plan hook gives it, where each job would run and what is not placed: for review, PR PR's
  merge with the base branch, both as the clone has them (this command fetches nothing); for nightly and weekly, the
  base branch's tip. The trees go into SCRATCH (`hook_trees`).
- `hook_trees(repo, base_sha, merge_tree, scratch) -> {base_tree, tree}`: the base commit's tree and the merge's (a
  tree id; None for nightly and weekly) unpacked into folders PR code reads (trees.unpack) under SCRATCH.
- REPRO_POLL_S: the wait between `repro`'s passes over its run (seconds).
- `repro(cfg, store, run_id, test, *, backends, say=print, sleep=time.sleep, now=None) -> code`: `rk tests repro RUN-ID
  TEST`: a new run that reruns TEST of run RUN_ID (runs.repro) on BACKENDS ({name: Backend}), moved on in the foreground
  (runs.advance, its record saved after each pass) until it ends, each pass's lines said; then its failure stack
  (results.stack) and each failure's reproduce block. REFUSED for a run the state has not, or a test none of its jobs
  failed or reran.
- `pin_lines(ledger, cfg, verb, words) -> (code, lines)`: set-pin ENV COMPONENT VALUE, approve-pin ENV, decline-pin
  ENV, pins: the pin ledger (envs.Ledger) read and decided; a pin is set only for a component the settings name.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

from .. import config, features, gitops, paths, prcode, runtime_config
from . import envs, hooks, place, results, runs, settings, trees

VERBS = {
    "plan": "--context C [--pr N]",
    "set-pin": "ENV COMPONENT VALUE",
    "approve-pin": "ENV",
    "decline-pin": "ENV",
    "pins": "",
    "repro": "RUN-ID TEST",
}
REFUSED = 4
REPRO_POLL_S = 10


def hook_trees(repo: str, base_sha: str, merge_tree, scratch: str) -> dict:
    """The base and merge trees unpacked under SCRATCH."""
    os.makedirs(scratch, exist_ok=True)
    out = {"base_tree": os.path.join(scratch, "base_tree"), "tree": None}
    trees.unpack(repo, base_sha, out["base_tree"])
    if merge_tree:
        out["tree"] = os.path.join(scratch, "tree")
        trees.unpack(repo, merge_tree, out["tree"])
    return out


def _rev(repo: str, ref: str) -> str:
    try:
        return gitops.git(
            repo, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}"
        ).strip()
    except gitops.GitError:
        return ""


def plan_lines(
    cfg,
    context_name: str,
    pr,
    *,
    repo,
    package_root,
    deploy_folder,
    python,
    slot,
    scratch,
):
    """The plan of CONTEXT_NAME, placed, as lines."""
    ctx = settings.context(cfg, context_name)
    base_ref = config.develop_ref(cfg)
    base = _rev(repo, base_ref)
    if not base:
        return REFUSED, [f"REFUSED: the clone has no {base_ref}; the tick fetches it"]
    shas = {"base": base, "base_branch": config.base_branch(cfg)}
    changed: list = []
    merge = None
    if ctx["kind"] == "pull_request":
        if pr is None:
            return REFUSED, [
                "REFUSED: name a PR: rk tests plan --context review --pr N"
            ]
        head = _rev(repo, f"refs/remotes/origin/pr{pr}")
        if not head:
            return REFUSED, [
                f"REFUSED: the clone has no head of PR {pr}; its review fetches it"
            ]
        merge, conflicts = gitops.merge_tree(repo, base, head)
        if not merge or conflicts:
            return REFUSED, [f"REFUSED: PR {pr} does not merge cleanly with {base_ref}"]
        shas["head"] = head
        changed = gitops.changed_files(repo, base, head)
    runners = place.views(cfg, ctx)
    where = hook_trees(repo, base, merge, scratch)
    doc = hooks.plan_input(
        cfg,
        ctx,
        runners=runners,
        shas=shas,
        trees=where,
        changed_files=changed,
        pr=pr if ctx["kind"] == "pull_request" else None,
    )
    got = hooks.plan(
        cfg,
        ctx,
        runners=runners,
        plan_input=doc,
        package_root=package_root,
        base_tree=where["base_tree"],
        deploy_folder=deploy_folder,
        python=python,
        slot=slot,
    )
    title = (
        f"plan for {context_name}"
        + (f" (PR {pr})" if pr is not None else "")
        + f" at base {base[:8]}"
    )
    if got["problem"]:
        return REFUSED, [f"{title}: INCOMPLETE: {got['problem']}"] + [
            f"  refused: {r}" for r in got["refused"]
        ]
    lines = [f"{title}: {len(got['placements'])} runs"]
    lines += [
        f"  {p['run']} -> {p['runner']}" + ("" if p["blocking"] else " (non-blocking)")
        for p in got["placements"]
    ]
    if got["not_placed"]:
        lines.append("not placed:")
        lines += [f"  {g['run']}: {g['why']}" for g in got["not_placed"]]
    lines += [f"note: {n}" for n in (got["plan"] or {}).get("notes") or []]
    return 0, lines


def repro(
    cfg,
    store,
    run_id: str,
    test: str,
    *,
    backends: dict,
    say=print,
    sleep=time.sleep,
    now=None,
) -> int:
    """`rk tests repro RUN-ID TEST`: see the module's docstring."""
    try:
        old = runs.load(store, run_id)
    except (OSError, ValueError):
        say(f"REFUSED: no run {run_id} in the test runs' state")
        return REFUSED
    try:
        ctx = settings.context(cfg, old["context"])
        run = runs.repro(old, test, ctx, now=now)
    except ValueError as exc:
        say(f"REFUSED: {exc}")
        return REFUSED
    pins = old.get("pins") or {}
    w = runs.where(
        cfg, store, old["context"], backends, lambda env: dict(pins.get(env) or {})
    )
    say(f"repro of {test} from {run_id}: run {run['id']}")
    while True:
        for line in runs.advance(run, w):
            say(f"  {line}")
        runs.save(store, run)
        if run["ended"]:
            break
        sleep(REPRO_POLL_S)
    for line in results.stack(run):
        say(line)
    for e in run["jobs"]:
        for name, block in sorted((e.get("reproduce") or {}).items()):
            say("")
            say(f"reproduce {name}:")
            for line in block:
                say(f"  {line}")
    return 0


def pin_lines(ledger, cfg, verb: str, words: list) -> tuple[int, list]:
    """A pin verb run on LEDGER."""
    want = {"set-pin": 3, "approve-pin": 1, "decline-pin": 1, "pins": 0}[verb]
    if len(words) != want:
        return REFUSED, [f"REFUSED: rk tests {verb} {VERBS[verb]}".rstrip()]
    comps = settings.environments(cfg)
    if verb == "pins":
        lines = []
        for env, by in sorted(ledger.all().items()):
            for comp in sorted(by):
                e = ledger.entry(env, comp)
                cited = ", ".join(e["cited"]) or "none"
                lines.append(
                    f"{env} {comp}: active {e['active']}, candidate {e['candidate']}, cited {cited}"
                )
        return 0, lines or ["no pins yet"]
    env = words[0]
    if env not in comps:
        return REFUSED, [
            f"REFUSED: no environment {env} in features.test_runs.environments"
        ]
    if verb == "set-pin":
        comp, value = words[1], words[2]
        if comp not in [c.get("name") for c in comps[env]]:
            return REFUSED, [f"REFUSED: environment {env} has no component {comp}"]
        ledger.set_pin(env, comp, value)
        return 0, [
            f"{env} {comp}: candidate {value}; approve it with rk tests approve-pin {env}"
        ]
    try:
        decided = ledger.approve(env) if verb == "approve-pin" else ledger.decline(env)
    except ValueError as exc:
        return REFUSED, [f"REFUSED: {exc}"]
    word = "active" if verb == "approve-pin" else "declined"
    return 0, [f"{env} {comp}: {word} {pin}" for comp, pin in sorted(decided.items())]


def deploy_hooks(environ=None) -> str | None:
    """The folder of `deploy:` hooks: see the module's docstring."""
    if not runtime_config.delivered(environ):
        return None
    return str(runtime_config.SETTINGS_DIR)


def _python(cfg) -> str:
    venv = paths.get(cfg, "venv") if cfg else ""
    py = os.path.join(str(venv), "bin", "python3") if venv else ""
    return py if py and os.path.exists(py) else sys.executable


def main(
    args,
    cfg,
    store,
    slot=prcode.Slot,
    package_root=None,
    deploy_folder=None,
    backends=None,
    sleep=time.sleep,
) -> int:
    """`rk tests <verb>`: see the module's docstring."""
    if not settings.enabled(cfg):
        print(
            "OFF: test runs are off (features.test_runs.enabled), so nothing was done."
        )
        return features.EXIT_OFF
    if args.verb == "plan":
        if not args.context:
            print("REFUSED: name a context: rk tests plan --context C [--pr N]")
            return REFUSED
        with tempfile.TemporaryDirectory(prefix="rk-tests-plan-") as scratch:
            code, lines = plan_lines(
                cfg,
                args.context,
                args.pr,
                repo=str(paths.get(cfg, "repo")),
                package_root=str(package_root or paths.PACKAGE),
                deploy_folder=(
                    deploy_hooks() if deploy_folder is None else deploy_folder
                ),
                python=_python(cfg),
                slot=slot,
                scratch=scratch,
            )
    elif args.verb == "repro":
        if len(args.words) != 2:
            print(f"REFUSED: rk tests repro {VERBS['repro']}")
            return REFUSED
        if backends is None:
            work_root = os.path.join(str(paths.get(cfg, "scratch")), "testruns")
            backends = runs.backends_for(
                cfg, store, str(paths.get(cfg, "repo")), work_root
            )
        return repro(
            cfg, store, args.words[0], args.words[1], backends=backends, sleep=sleep
        )
    else:
        ledger = envs.Ledger(envs.ledger_folder(store.dir))
        code, lines = pin_lines(ledger, cfg, args.verb, list(args.words))
    print("\n".join(lines))
    return code
