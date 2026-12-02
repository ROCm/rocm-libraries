# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tree checks: rules for classes of bug that read a PR's trees whole, not only its added lines. A family of the
peer checks (peer_checks.register): tools/peer_checks.py runs one, and each is its own section of every review's
checks (review.checks_script), on the merge when there is one.

A check reads a `Trees`, through git alone: the merged tree (the base branch's tip with the head merged, the checks'
own merge commit; the head when there is no merge), the head, the merge base of the head with the base branch, the base
branch's tip (`tip`: with the PR's own changes, it stands in for the tree the PR lands in when the merge fails), what
the PR changes (prtree.changes) and its added and removed lines (pr_lines.pr_diff), and the PR's title and body when
the run is given them (pr/meta.md). Git reads only: the checks run no PR code.

Each check's function FN(trees, values) returns its items, each {"at": "<path>:<line>", "what": "<one line>"}, with
"lead": True for an item that is a lead whatever the check is (a problem the base has too, in what the PR touches; a
form of the check that is often fine as it stands), its text saying why, and "more": text the section shows after the
item's text that names what can change while the PR does not (a place in the base's tree, a count of other files),
which the carry of a merge-only head leaves out (peer_carry). VALUES are the repository's values the check reads (KEYS,
the package keys of the section tree_checks), each string's `<ROCKE_PATH>` standing for the watched folder
(registry.with_folder). A check that cannot read what it needs raises prtree.NotRun.
A check's lead items fail nothing; a check whose items are all leads passes, and its status line counts them
(peer_checks.verdict). Each runs at lower priority (NICE), TIME_LIMIT_S seconds at most.
"""

from __future__ import annotations

import functools
import pathlib

from . import (
    contracts,
    copies,
    ctest_entries,
    gitops,
    parallels,
    prtree,
    references,
    registry,
    surface,
    untested,
)
from .pr_lines import pr_diff

SECTION = "tree_checks"  # the package keys' section (KEYS)
TIME_LIMIT_S = 300  # each check's time box in a review's checks
NICE = True  # each runs at lower priority in a review's checks


class Trees:
    """The trees one PR's checks read. Each listing and file text is read from the clone once. MB and DIFF, when the
    caller has them, are the merge base and pr_diff's added and removed lines, merge base to head.
    """

    def __init__(
        self,
        repo: str,
        head: str,
        base: str,
        K: str,
        merged: str | None = None,
        meta: str | None = None,
        mb: str | None = None,
        diff: dict | None = None,
    ):
        self.repo, self.head, self.K = repo, head, K
        self.mb = mb or prtree.merge_base(repo, base, head)
        self.tip = gitops.git(
            repo, "rev-parse", "--verify", f"{base}^{{commit}}", lazy=False
        ).strip()
        self.merged = merged or head
        self.meta = meta
        self._listing: dict[tuple[str, str], dict[str, str]] = {}
        self._texts: dict[tuple[str, str], str | None] = {}
        self._changes: list[dict] | None = None
        self._diff: dict | None = diff

    def ids(self, rev: str, under: str | None = None) -> dict[str, str]:
        """path -> object id (a file's blob, a submodule's commit) of each entry under UNDER (the watched folder by
        default, "" the whole tree) at REV, read from its trees alone: files with the same id have the same text.
        """
        under = self.K if under is None else under
        key = (rev, under)
        if key not in self._listing:
            out = gitops.git(
                self.repo,
                "-c",
                "core.quotepath=false",
                "ls-tree",
                "-r",
                "-z",
                rev,
                "--",
                under or ".",
                lazy=False,
            )
            entries = (rec.split("\t", 1) for rec in out.split("\0") if "\t" in rec)
            self._listing[key] = {path: meta.split()[2] for meta, path in entries}
        return self._listing[key]

    def files(self, rev: str, under: str | None = None) -> list[str]:
        """The paths of the files under UNDER (the watched folder by default, "" the whole tree) at REV."""
        return list(self.ids(rev, under))

    def texts(self, rev: str, paths: list[str]) -> dict[str, str | None]:
        """Each path's text at REV (None when REV has no such file), the blobs the clone lacks fetched first."""
        want = [p for p in dict.fromkeys(paths) if (rev, p) not in self._texts]
        if want:
            prtree.prefetch(self.repo, rev, want)
            got = gitops.cat_blobs(self.repo, [f"{rev}:{p}" for p in want])
            for p in want:
                self._texts[(rev, p)] = got.get(f"{rev}:{p}")
        return {p: self._texts[(rev, p)] for p in paths}

    def text(self, rev: str, path: str) -> str | None:
        return self.texts(rev, [path])[path]

    def grep(
        self, rev: str | None, needles, under: list[str], words: bool = False
    ) -> dict[str, set[int]]:
        """path -> the 1-based numbers of its lines that hold one of NEEDLES (fixed text; WORDS: as whole words), for
        each text file under UNDER (folders or git pathspecs; the whole tree when empty) at REV, or in the clone's
        working tree when REV is None, that has such a line (gitops.grep_lines).
        """
        return {
            path: set(lines)
            for path, lines in gitops.grep_lines(
                self.repo, rev, needles, under, words
            ).items()
        }

    @property
    def changes(self) -> list[dict]:
        """What the PR changes, merge base to head (prtree.changes)."""
        if self._changes is None:
            self._changes = prtree.changes(self.repo, self.mb, self.head)
        return self._changes

    @property
    def diff(self) -> dict:
        """path -> its added and removed lines, merge base to head (pr_lines.pr_diff)."""
        if self._diff is None:
            self._diff = pr_diff(self.repo, self.mb, self.head, removed=True)
        return self._diff


def trees(c) -> Trees:
    """The Trees of a peer check's run context C (peer_checks.run): its repository, head, base, merge base, watched
    folder and diff, the merge it is given (--merged) and the staged title and body (--meta) when it can be read.
    """
    meta = None
    if c.meta_file:
        try:
            meta = pathlib.Path(c.meta_file).read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            meta = None
    return Trees(c.repo, c.head, c.base, c.K, c.merged, meta, mb=c.mb, diff=c.diff)


def _run(fn):
    """A peer line check's function for a tree check FN(trees, values): its values with the watched folder put in. FN
    is its __wrapped__."""

    @functools.wraps(fn)
    def line_check(c):
        return fn(trees(c), registry.with_folder(c.v, c.K))

    return line_check


# check -> (status tag, status key, section title, lead)
CHECKS = {
    "registration": (
        "REGISTRATION",
        "registration",
        "CTest registration (a test the build registers that cannot run, or runs with the wrong tool)",
        False,
    ),
    "untested": (
        "UNTESTED",
        "untested",
        "Behaviour no test names (a refusal the PR adds, the last tests of a symbol it deletes, expectations it "
        "changes)",
        False,
    ),
    "references": (
        "REFERENCES",
        "references",
        "References (paths, tests and documents prose cites that the tree does not have; removal notes naming what "
        "the code still has)",
        False,
    ),
    "copies": (
        "COPIES",
        "copies",
        "Copies (a copy of a changed file that keeps what the PR changes; a function the PR adds that repeats one "
        "nearby)",
        False,
    ),
    "parallels": (
        "PARALLELS",
        "parallels",
        "Parallel sets (cases recorded for one sibling only, parallel files only some of which the PR tests, "
        "constants two languages mirror that differ)",
        False,
    ),
    "surface": (
        "SURFACE",
        "surface",
        "Surface changes the title and body do not name (removed public names, changed signatures, exception types, "
        "new refusals of existing functions, versions and install rules)",
        False,
    ),
    "contracts": (
        "CONTRACTS",
        "contracts",
        "Command-line contracts (options a program does not accept; callers that pass the other opt-out switches of "
        "a program but not one the PR adds)",
        False,
    ),
}
# check -> the package keys it reads, by their names in the section tree_checks (registry.PACKAGE_KEYS describes each).
KEYS = {
    "registration": ("pending_registries", "pending_whole_file", "scheduled_labels"),
    "untested": ("project_roots", "golden_files", "numeric_tests", "golden_family"),
    "references": ("project_roots",),
    "parallels": ("project_roots", "golden_files", "sibling_groups"),
    "surface": ("project_roots",),
    "contracts": ("project_roots",),
}
VALUES_ONLY = ()  # each check reads the trees with its values blank too
NEEDS = {check: ("meta", "merged") for check in CHECKS}
LINE_CHECKS = {
    "registration": (
        _run(ctest_entries.check),
        "registration problem",
        "registration problems",
        "the CTest entries the PR adds or changes break none of the registration rules",
    ),
    "untested": (
        _run(untested.check),
        "untested behaviour",
        "untested behaviours",
        "every refusal the PR adds, test it deletes and expectation it changes is still named by a test",
    ),
    "references": (
        _run(references.check),
        "unresolved reference",
        "unresolved references",
        "every path, test and document the PR's prose cites resolves, and no removal note names what the code "
        "still has",
    ),
    "copies": (
        _run(copies.check),
        "copy left behind",
        "copies left behind",
        "no copy of a file the PR changes keeps the lines it changes, and no function it adds repeats one nearby",
    ),
    "parallels": (
        _run(parallels.check),
        "parallel difference",
        "parallel differences",
        "the PR leaves no member of a parallel set unlike the others",
    ),
    "surface": (
        _run(surface.check),
        "unnamed surface change",
        "unnamed surface changes",
        "the title and body name every change the PR makes to the product's surface",
    ),
    "contracts": (
        _run(contracts.check),
        "contract problem",
        "contract problems",
        "every call the PR adds or changes passes only options its program accepts, and no caller misses an "
        "opt-out switch the PR adds",
    ),
}
