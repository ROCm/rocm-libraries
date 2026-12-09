# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the CI at a PR's head covers of what the PR changes (rkmon_lib/ci_scope.py), for the checks' 'CI at head'
section; git reads and GETs only.

Usage: python -I ci_scope.py --repo R --head SHA [--base REV] [--rocke-path K] [--reviewed SHA] [--json FILE]
       [--cache DIR]

Prints the watched folder's test jobs that ran (config develop_rocke_job_pattern; those on a GPU when a job names an
arch), the test jobs and the required checks (develop's rules) still running, whether the logs read ran the watched
folder's CTest entries (those it registers at the head), the arches the PR reaches and those the test jobs that ran run
on, then each coverage item (rkmon_lib/ci_scope.py: NO_TESTS and BASE, then ARCH); an item that stood at --reviewed
(our reviewed head) too says so. Then two last lines: "CISCOPE pass|fail|skip <detail>" for NO_TESTS and BASE, a flag,
and "CIARCH pass|fail|skip <detail>" for ARCH, a lead; each fails only for an item that is new since --reviewed, and
both pass while the CI jobs the coverage rules read still run (nothing is decided yet) or when the PR changes nothing in the watched
folder's project. --json writes the facts the post gate's CI premise and the tick read (ci_scope.read_facts): {"head",
"in_scope", "ci_change", "registered", "reach", "items", "pending"}. --cache: the folder for the job logs' CTest
entries (ci_scope.LogNames). Exit 1 when a GitHub read failed (the check runs, or a job's log), so the checks run it
once more when it failed on the network (rkmon_lib/review.py, NET_FN); else 0.
"""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True  # the toolkit's folder is read-only at run time
sys.path.insert(0, str(ROOT))
from rkmon_lib import (  # noqa: E402
    applied,
    ci_runs,
    ci_scope,
    config,
    ctest_entries,
    gh,
    gitops,
    prtree,
    snapshot,
    store,
)
from rkmon_lib.tree_checks import Trees  # noqa: E402

SHOWN = 8  # the jobs a list names


def short(names: list[str]) -> str:
    """NAMES by their last ` / ` part, SHOWN at most."""
    out = [n.rsplit(" / ", 1)[-1] for n in names[:SHOWN]]
    return "; ".join(out) + (
        f" (+{len(names) - SHOWN} more)" if len(names) > SHOWN else ""
    )


def tree_facts(repo: str, head: str, base: str, K: str) -> dict:
    """What the coverage rules read of the trees: the PR's changed files in the project, the CI workflow files it
    changes, the CTest entries the watched folder registers at the head, and the arches its changes reach.
    """
    trees = Trees(repo, head, base, K)
    scope = ci_scope.project(K)
    changed = [c["new"] or c["old"] for c in trees.changes]
    mine = [p for p in changed if p == scope or p.startswith(scope.rstrip("/") + "/")]
    facts = {
        "in_scope": bool(mine),
        "ci_change": any(ci_scope.CI_FILE.search(p) for p in changed),
        "registered": [],
        "reach": {},
    }
    if not mine:
        return facts
    facts["registered"] = sorted(
        ci_scope.registered_names(ctest_entries.entries_at(trees, head))
    )
    present = [c["new"] for c in trees.changes if c["new"]]
    shared = ci_scope.shared_files(present, scope)
    incl = {}
    if shared:
        listing = trees.files(head, scope)
        prtree.prefetch(
            repo,
            head,
            [p for p in listing if p.rsplit(".", 1)[-1] in ci_scope.CODE_EXT],
        )
        incl = ci_scope.includers(repo, scope, shared, rev=head)
    facts["reach"] = ci_scope.reach(present, scope, incl)
    return facts


def arch_items(items: list[dict], arch: bool) -> list[dict]:
    """The ARCH items of ITEMS (arch true), or the others."""
    return [i for i in items if (i["rule"] == "ARCH") == arch]


def status(tag: str, new: list[dict], standing: list[dict], what: str) -> str:
    if new:
        return f"{tag} fail {'; '.join(i['key'] for i in new)}: {new[0]['what']}"
    if standing:
        return f"{tag} pass {len(standing)} {what} standing since our reviewed head"
    return f"{tag} pass no {what}"


def report(
    cfg: dict, a, names: ci_scope.LogNames
) -> tuple[list[str], dict | None, bool]:
    """The section's lines, the facts for --json (None when not read) and whether a GitHub read failed."""
    try:
        facts = tree_facts(a.repo, a.head, a.base, a.rocke_path)
    except (prtree.NotRun, gitops.GitError, OSError, subprocess.SubprocessError) as exc:
        why = str(exc).strip().splitlines()[-1:] or ["?"]
        return (
            [
                f"CISCOPE skip the trees were not read ({why[0][:160]})",
                "CIARCH skip the trees were not read",
            ],
            None,
            False,
        )
    facts["head"] = a.head
    if not facts["in_scope"]:
        return (
            [
                f"the PR changes nothing in {ci_scope.project(a.rocke_path)}",
                "CISCOPE pass the PR changes nothing in the watched folder's project",
                "CIARCH pass the PR changes nothing in the watched folder's project",
            ],
            facts,
            False,
        )
    try:
        last = ci_runs.latest(ci_runs.check_runs(cfg, a.head))
    except gh.GhError as exc:
        sys.stderr.write(f"{exc}\n")
        return (
            [
                f"NOT RUN: the check runs at {a.head[:10]} were not read ({str(exc)[:120]})",
                "CISCOPE skip the check runs were not read",
                "CIARCH skip the check runs were not read",
            ],
            facts,
            True,
        )
    items, seen = ci_scope.items_at(cfg, last, facts, names, a.rocke_path)
    before = None
    if a.reviewed and a.reviewed != a.head:
        try:
            at_reviewed = ci_runs.latest(ci_runs.check_runs(cfg, a.reviewed))
            before, _ = ci_scope.items_at(cfg, at_reviewed, facts, names, a.rocke_path)
        except gh.GhError as exc:
            sys.stderr.write(f"{exc}\n")
    new, standing = ci_scope.split_standing(items, before)
    try:
        required = snapshot.required_contexts(cfg)
    except gh.GhError:
        required = []
    pending = ci_scope.pending(last, ci_scope.test_pattern(cfg), required)
    facts["items"], facts["pending"] = items, pending
    answer = seen["entries"]
    out = [
        f"test jobs that ran (develop_rocke_job_pattern): {len(seen['ran'])}"
        + (f": {short(seen['ran'])}" if seen["ran"] else ""),
    ]
    if pending:
        out.append(
            f"still running, test jobs and required checks ({len(pending)}): {short(pending)}"
        )
    if seen["running"]:
        out.append(
            f"the CI jobs the coverage rules read still run ({len(seen['running'])}): coverage is decided once "
            "they have finished (the post gate reads them again, and the tick once a green review is posted)"
        )
    if answer[0] == "yes":
        out.append(
            f"the watched folder's CTest entries ({len(facts['registered'])} at the head): "
            f"{short([answer[1]])} runs {', '.join(answer[2])}"
        )
    elif answer[0] == "no":
        out.append(
            f"the watched folder's CTest entries ({len(facts['registered'])} at the head): none in the logs "
            f"of {short(answer[1].split('; '))}"
        )
    elif answer[1]:
        out.append(f"the watched folder's CTest entries: not told ({answer[1]})")
    if facts["reach"]:
        unnamed = [
            x
            for x in facts["reach"]
            if not any(
                ci_scope.covers(c, x) or ci_scope.covers(x, c) for c in seen["known"]
            )
        ]
        out.append(
            f"arches the PR reaches: {', '.join(facts['reach'])}; the test jobs that ran run on: "
            f"{', '.join(seen['arches']) or 'none named'}"
            + (f"; no CI job at the head names {', '.join(unnamed)}" if unnamed else "")
        )
    keys = {i["key"] for i in standing}
    for i in items:
        out.append(
            f"{i['rule']}: {i['what']}"
            + (" (standing since our reviewed head)" if i["key"] in keys else "")
        )
    if seen["running"]:
        wait = f"the CI jobs the coverage rules read still run ({len(seen['running'])}): not decided yet"
        out += [f"CISCOPE pass {wait}", f"CIARCH pass {wait}"]
    else:
        out += [
            status(
                "CISCOPE",
                arch_items(new, False),
                arch_items(standing, False),
                "coverage item",
            ),
            status(
                "CIARCH", arch_items(new, True), arch_items(standing, True), "arch item"
            ),
        ]
    return out, facts, names.failed > 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--base", default="", type=prtree.base_argument)
    ap.add_argument("--rocke-path", default="", type=prtree.folder_argument)
    ap.add_argument("--reviewed", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--cache", default="")
    a = ap.parse_args(argv)
    try:  # the monitor home's configuration (RKMON_HOME), as rk reads it
        cfg = store.load_config()
    except config.ConfigError as exc:
        return applied.refuse(exc)
    gh.configure(cfg)  # the gh binary and its login's folder, as rk sets them
    names = ci_scope.LogNames(cfg, a.cache or None)
    out, facts, failed = report(cfg, a, names)
    print("\n".join(out))
    if a.json and facts is not None:
        pathlib.Path(a.json).write_text(
            json.dumps(facts, sort_keys=True), encoding="utf-8"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
