# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The checks' 'Stacked and carried content' section (rkmon_lib/carried.py): the commits PR N carries that another open
PR's own commits hold too, with their files, which are in this PR's scope (it lands them, whichever of the two lands
first), and, for a PR whose base branch is another open PR's head branch, one line naming that PR (its content is that
PR's own, read by its review, and hidden from this PR's diff). Each open PR's own change is read as the clash scan reads
it (clashes.open_prs, own_base); the PRs stacked with N are left out of the comparison. Reads the state and the clone;
git reads only.

Usage: python3 -I carried.py N --head SHA [--base REF] [--state FILE] [--config FILE]

Prints the stacked line, each carried finding (the other PR, the commits, the files, FILES_SHOWN at most), then one
last line, "CARRIED pass|fail|skip <detail>": fail when this PR carries another open PR's commits (a lead: the files are
in scope, never a finding by themselves), skip when the clone cannot read the PR's range.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True  # the toolkit's folder is read-only at run time
sys.path.insert(0, str(ROOT))
from rkmon_lib import carried, clashes, config, gitops, paths  # noqa: E402

FILES_SHOWN = 40


def _files(repo: str, shas: list[str]) -> list[str]:
    got = carried.files_of(repo, shas)
    more = (
        [f"  (+{len(got) - FILES_SHOWN} more files)"] if len(got) > FILES_SHOWN else []
    )
    return [f"  {p}" for p in got[:FILES_SHOWN]] + more


def _base_owner(st: dict, n: int, branch: str) -> int | None:
    """The open PR (other than N) whose head branch is BRANCH."""
    for k, r in sorted((st.get("prs") or {}).items(), key=lambda kv: int(kv[0])):
        if int(k) != n and r.get("status") == "open" and r.get("head_ref") == branch:
            return int(k)
    return None


def report(
    repo: str, st: dict, n: int, head: str, base: str, develop: str
) -> list[str]:
    """The section's lines for PR N at HEAD, its base branch's ref in the clone BASE; DEVELOP the repository's base
    branch (config.base_branch)."""
    prs = clashes.open_prs(st, develop)
    stack = (prs.get(n) or {}).get("stack") or set()
    branch = ((st.get("prs") or {}).get(str(n)) or {}).get("base")
    dev = gitops.branch_ref(develop)
    owner = None if gitops.is_develop(branch, develop) else _base_owner(st, n, branch)
    out, found = [], []
    try:
        if owner is not None:
            shas = carried.stacked(repo, dev, base)
            out.append(
                f"stacked: the base is #{owner}'s head branch {branch}, with {len(shas)} commits not on {develop}: "
                f"#{owner}'s own, which its review reads; this PR's diff does not show them"
            )
        others = [
            (k, p["head"], clashes.own_base(repo, p, dev))
            for k, p in sorted(prs.items())
            if k != n and k not in stack
        ]
        hits, unread = carried.carried(repo, base, head, others)
        for m, shas in sorted(hits.items()):
            out.append(
                f"carried: {len(shas)} of this PR's commits are also #{m}'s own (newest {shas[0][:10]}); they land "
                "with this PR, and their files are in this PR's scope: review them here, not as the other PR's:"
            )
            out += _files(repo, shas)
            found.append(f"#{m}'s commits ({len(shas)})")
    except gitops.GitError as exc:
        return [f"CARRIED skip the PR's commits were not read ({str(exc)[:160]})"]
    if unread == 1:
        out.append("(1 other open PR not read: the clone lacks its head or range)")
    elif unread:
        out.append(
            f"({unread} other open PRs not read: the clone lacks their heads or ranges)"
        )
    if found:
        out.append(
            f"CARRIED fail carries {'; '.join(found)}: their files are in this PR's scope"
        )
    else:
        out.append("CARRIED pass carries no other open PR's commits")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", type=int)
    ap.add_argument("--head", required=True)
    ap.add_argument(
        "--base",
        default="",
        help="the PR's base branch's ref in the clone (default: develop's, the repository's base branch)",
    )
    ap.add_argument(
        "--state", default=None, help="default: the monitor home's state/state.json"
    )
    ap.add_argument(
        "--config",
        default=None,
        help="default: the monitor home's config.json (RKMON_HOME)",
    )
    a = ap.parse_args(argv)
    cfg = config.load(
        pathlib.Path(a.config) if a.config else None, check=False
    )  # its paths resolved
    st = json.loads(
        pathlib.Path(a.state or config.state_dir() / "state.json").read_text()
    )
    develop = config.base_branch(cfg)
    base = a.base or gitops.branch_ref(develop)
    print("\n".join(report(paths.get(cfg, "repo"), st, a.n, a.head, base, develop)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
