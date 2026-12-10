# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Zero-inference checks from what peer reviewers catch and our reviews did not raise first (peer_reviewer_gap.md), each
its own section of a review's checks. Git, the PR's staged metadata and GitHub reads only; read-only.

Flags (a fail counts like the other check flags: a merge-only head that has one goes to verification):
- threads: the PR's live review threads no owner answered: unresolved, not outdated, started by someone other than the
  PR's owners (its author and its commits' authors) and not by a bot (Copilot counts), with no comment from an owner;
- trackers: tracker IDs of any prefix in added lines (`<KEY>-<n>`, of any project): the repo keeps
  internal tracker references out of committed artifacts. Names of a standard or a register that look like one
  (`IEEE-754`, rocKE's semantic register IDs `SEM-<n>`) are allowed (config `tracker_allow`); data files (.json,
  .csv, …) are not read;
- envdocs: an environment variable of the repository's prefix (env_prefix) that non-test code newly reads (getenv,
  environ.get, environ[...], an env-reading helper) and that the repository's env doc (env_doc) at the head does not
  name (the PR's own edit of it counts; a documented `<PREFIX>X_*` family covers its members); a name the merge base's
  code has is not new;
- testlists: a new `test_*.py` in a folder whose tests run only from lists (listed_test_folders) that no
  CMakeLists.txt, .cmake or YAML file under the watched folder's parent names, by file name or by a directory above it
  (no CI lane runs it);
- cppenv: a `getenv` call in added C/C++ lines outside tests (rule_scan reads Python only);
- title: a PR title that is not a Conventional Commits title, `type(scope): subject`;
- splittaut: a string literal that holds the separator tested against split()'s pieces (`"_dg" not in s.split("_")`:
  always true, so the assertion cannot fail);
- sibimports: a test's bare import of a sibling test module (`from test_x import …`) when neither the file nor a
  conftest.py beside it puts the directory on sys.path (pytest's importlib mode does not);
- workload: M<m>N<n>K<k> sizes in an added kernel name (name lines, golden files): name by operation, not workload;
- prnumbers: pull-request references in added lines of any non-data file, code and docs (`#1234`, `PR #567`,
  `<repo>#123` for the watched repository, `/pull/N`): the operator's repo rule, the repo states generalized facts,
  never a ledger;
- perfnotes: a measured timing or speedup in an added source comment or docstring (`~18 s`, `3.5% faster`,
  `2-4x slowdowns`, `40% fewer`, `<n> GB/s`, `well under a second`; platform/AGENTS.md: source comments stay
  qualitative), or on a line the PR keeps within 5 lines of one it adds to the same comment (a figure carried
  forward); a parameter (a timeout, a default, a gap, a bound) is not one; tests are not read;
- backedges: a file of one layer newly reaching into a layer it must not use (layers: in a line's code, an import of
  that layer's packages, a bare `import <package>` only for the rule's bare names, a sys.path edit, a ../<layer>/
  path; comment, docstring and string text does not count) at a target it did not reach at the merge base;
- abiversion: an interface's layout lines (abi: its kernargs or signature, say) changed in a file whose ABI version
  string (abi: `abi_version`, `*_ABI*`, say) the PR leaves untouched;
- arraywrites: a fixed array indexed past its slots with no bound check: a C array written through a running index
  at more sites than it has slots, more so than at the merge base (a moved file is compared with its old path); a loop
  on an added line that indexes a fixed array (a C array or std::array, through an alias too) up to a bound the spec
  sets (a spec field, or a name assigned from one), with no comparison of the bound, or of what it is made from, with
  a size in the PR's changed files of its folder and the headers they include from there;
- nanblind: numeric tests a wrong output passes: an error-vs-tolerance failure test NaN passes (`if err >= tol:`,
  `(err > tol).sum()`), no isnan nearby; an output a test fills with zeros, hands to a call that writes into it (a
  launch or a kernel, or a call made for its effect that gets the output as an argument and does not only check, show,
  keep or copy it, nor build an object of a class from it) and reads after it (an element the kernel never writes
  matches a zero reference), unless the test fills it, or its name (a workspace, histogram, counter, accumulator) or a
  comment above it says the kernel adds into it;
- optimports: a test module importing an optional package (optional_modules) at module level with no importorskip;
- mdheadings: a numbered Markdown heading the PR adds whose number repeats at its level.
Leads (never flags):
- peerleads: a request field forced to bool (`bool(req.x)`, `bool(kwargs.get(...))`, `bool(params[...])`: Rule 4,
  refuse a bad value, never normalize it; `int(...)`/`float(...)` of typed fields are everywhere and are not leads) in
  non-test library code (library_code); torch device queries in non-test library code (`torch.cuda.get_device_properties`,
  `torch.version.hip`, …); a CMake `file(GLOB …)` without CONFIGURE_DEPENDS anywhere in the PR (a glob at install
  time may mean it);
- paritypair: files of one kind changed with no file of the kind the repository pairs them with in the PR
  (paired_changes: a shared lowerer and a parity `*_emit.{py,c}` pair, say; whether the change needs one is the
  verifier's call);
- unpack: a tuple-unpack target in an added line its function never reads;
- perfverdicts: a measurement's verdict in words with no figure (`measured faster`, `timed slower`, `timed ...,
  it passes the speed bar`) on a line perfnotes reads: source comments stay qualitative, and whether the words state
  a qualitative effect or a measured claim that goes stale is the verifier's call;
- perfrecords: a comment or docstring line the PR deletes that recorded a measured result (as perfnotes or
  perfverdicts reads one), within 5 lines of code the PR changes, unless the PR adds the line elsewhere: the change
  may undo what was measured.

The repository's own values (its folders, prefixes, names and file patterns: the names in parentheses above) are the
package keys of the section peer_checks, which the repository defaults set for their repository. KEYS names the keys
each check reads; `values(cfg, check)` gives their values in CFG, the package's for those it leaves out, and the review's
checks pass them to the tool (--values). A check that is those values alone (VALUES_ONLY) has nothing to check while
one of them is blank, and passes saying so.

NEEDS names what a check reads besides the PR's tree and diff: "meta", the PR's staged title and description
(--meta); "slug" and "pr", the repository and the PR's number (--slug, --pr: GitHub reads of the PR's review threads
and of its head's CI, and the repository's name in pull-request references). The review's checks pass them
(review.peer_args). A line check reads them from its run's context: `meta()` gives the title and the description,
`threads()` the PR's threads data (--threads-json, else GitHub's); each raises NotRun when the check was not given
them, and the check is not run.

The check families add their checks to this module's tables (`register`), each family a module that states its checks
as this one does (CHECKS, KEYS, VALUES_ONLY, LINE_CHECKS, and NEEDS when it reads more than the tree) and whose
docstring is their contract: rkmon_lib/lint_checks.py (lint packs on added lines), rkmon_lib/coverage_checks.py
(changes that let a test or a CI run pass without checking what it says it checks), rkmon_lib/pr_checks.py (the PR
as a whole: the evidence its kind of change asks, its size, the fixes its threads agreed), rkmon_lib/ci_checks.py
(the PR against its head's CI test reports: the tests and CTest entries CI skips, the entry-time data against CI's
durations) and rkmon_lib/tree_checks.py (rules that read the PR's trees whole: the merge, the head, the merge base and
the base's tip). They read a PR's lines through rkmon_lib/pr_lines.py, as this module does. A family may also state
SECTION, the section of its package keys (SECTIONS, by check: "peer_checks" when it states none), TIME_LIMIT_S, its
checks' time box in a review's checks (TIME_LIMIT_S, by check: review.PEER_BUDGET_S when it states none), and NICE, that
they run at lower priority there (NICE). A line check's run context (`run`) also has the base (--base), the merge it
is given (--merged; NEEDS "merged") and the staged metadata's file (--meta).

A line check's item may say it is a lead ("lead": True): it fails nothing, and the status line counts it (`leads_note`,
LEAD_COUNT: after a pass's detail, after the count of a fail's flags); the section shows flags first, then leads. An item's "more" is text the
section shows after its text, which a merge-only head's carry leaves out (peer_carry).

tools/peer_checks.py runs one check (or all) and prints its section, then one last line "<TAG> pass|fail|skip
<detail>"; the review's checks run each in its own section (review.checks_script)."""
from __future__ import annotations

import ast
import collections
import functools
import json
import pathlib
import posixpath
import re
import subprocess
import time
import types
import typing

from . import (
    ci_checks,
    coverage_checks,
    gitops,
    lint_checks,
    pr_checks,
    prtree,
    registry,
    tree_checks,
)
from .pr_lines import (
    CODE,
    CXX,
    DATA,
    DOC,
    IDENT,
    PY_TEST,
    TEST,
    Offsets,
    blank_cxx,
    code_lines,
    code_part,
    changed,
    comment_part,
    docstring_lines,
    file_texts,
    in_dir,
    is_comment,
    is_doc,
    item,
    old_path,
    parse_diff,
    parse_py,
    pr_diff,
    pr_meta,
    py_imports,
    rel_path,
    string_lines,
)

SHOWN = 25
# check -> (status tag, status key, section title, lead)
CHECKS = {
    "threads": (
        "THREADS",
        "threads",
        "Unanswered review threads (live: unresolved, not outdated, no owner reply)",
        False,
    ),
    "trackers": (
        "TRACKERS",
        "trackers",
        "Tracker IDs in added lines (any prefix)",
        False,
    ),
    "envdocs": (
        "ENVDOCS",
        "envdocs",
        "Environment variables newly read that the env docs lack",
        False,
    ),
    "testlists": (
        "TESTLISTS",
        "testlists",
        "New tests in no CMake or CTest list",
        False,
    ),
    "cppenv": ("CPPENV", "cppenv", "C/C++ getenv reads in added lines", False),
    "title": ("TITLE", "title", "PR title (Conventional Commits)", False),
    "splittaut": (
        "SPLITTAUT",
        "splittaut",
        "Split tautologies (a literal that contains the separator, tested against the "
        "pieces of split())",
        False,
    ),
    "sibimports": (
        "SIBIMPORTS",
        "sibimports",
        "Bare sibling test imports (pytest --import-mode=importlib, no sys.path insert)",
        False,
    ),
    "workload": (
        "WORKLOAD",
        "workload",
        "Workload sizes in kernel names (such as M256N128K64)",
        False,
    ),
    "prnumbers": (
        "PRNUMBERS",
        "prnumbers",
        "Pull-request references in added lines, code and docs (a repo rule of the "
        "operator, not of platform/AGENTS.md)",
        False,
    ),
    "perfnotes": (
        "PERFNOTES",
        "perfnotes",
        "Measured timings and speedups in source comments",
        False,
    ),
    "backedges": (
        "BACKEDGES",
        "backedges",
        "New back-edges into a layer a folder must not use",
        False,
    ),
    "abiversion": (
        "ABIVERSION",
        "abiversion",
        "Kernarg or signature changes with the kernel ABI string kept",
        False,
    ),
    "arraywrites": (
        "ARRAYWRITES",
        "arraywrites",
        "Fixed arrays indexed past their slots (more write sites than slots vs the merge base, loops to a bound "
        "the spec sets)",
        False,
    ),
    "nanblind": (
        "NANBLIND",
        "nanblind",
        "Numeric tests a wrong output passes (NaN-blind failure tests, zero-filled outputs)",
        False,
    ),
    "optimports": (
        "OPTIMPORTS",
        "optimports",
        "Optional packages imported at test module level, unguarded",
        False,
    ),
    "mdheadings": (
        "MDHEADINGS",
        "mdheadings",
        "Repeated numbered Markdown headings",
        False,
    ),
    "peerleads": (
        "PEERLEADS",
        "peerleads",
        "Peer-review leads, never a flag (bool() of request fields, torch device "
        "queries, file(GLOB) without CONFIGURE_DEPENDS)",
        True,
    ),
    "paritypair": (
        "PARITYPAIR",
        "paritypair",
        "Lead, never a flag: files changed with no file of the kind they pair with",
        True,
    ),
    "unpack": (
        "UNPACK",
        "unpack",
        "Lead, never a flag: unused tuple-unpack targets",
        True,
    ),
    "perfverdicts": (
        "PERFVERDICTS",
        "perfverdicts",
        "Lead, never a flag: measured verdicts in words in source comments",
        True,
    ),
    "perfrecords": (
        "PERFRECORDS",
        "perfrecords",
        "Lead, never a flag: deleted records of a measured result beside changed code",
        True,
    ),
}

# check -> the package keys it reads, by their names in the section peer_checks (registry.PACKAGE_KEYS describes each).
KEYS = {
    "envdocs": ("env_prefix", "env_doc"),
    "testlists": ("listed_test_folders",),
    "peerleads": ("library_code",),
    "backedges": ("layers",),
    "abiversion": ("abi",),
    "optimports": ("optional_modules",),
    "paritypair": ("paired_changes",),
}
# The checks that are their values alone: nothing to check while one of their keys is blank (peerleads' CMake lead
# needs none).
VALUES_ONLY = (
    "envdocs",
    "testlists",
    "backedges",
    "abiversion",
    "optimports",
    "paritypair",
)
# check -> what it reads besides the PR's tree and diff (this module's docstring): "meta", "slug", "pr".
NEEDS = {
    "title": ("meta",),
    "threads": ("slug", "pr"),
    "prnumbers": ("slug",),
}
SECTION = "peer_checks"
SECTIONS: dict[str, str] = (
    {}
)  # check -> the section of its package keys, when its family's is not SECTION
TIME_LIMIT_S: dict[str, int] = (
    {}
)  # check -> its time box in a review's checks, when its family states one
NICE: set[str] = set()  # the checks a review's checks run at lower priority
# A status line's count of a check's lead items (`leads_note`): after a pass's detail, after the count of a fail's flags.
LEAD_COUNT = re.compile(r" \(\+\d+ leads?\)(?=:|$)")


def section(check: str) -> str:
    """The section of CHECK's package keys (SECTIONS, else SECTION)."""
    return SECTIONS.get(check, SECTION)


def values(cfg: dict, check: str) -> dict:
    """The values of the keys CHECK reads (KEYS; every check's for "all"), by their names in their section: CFG's, the
    package's (config.defaults.json) for those it leaves out."""
    checks = KEYS if check == "all" else (check,)
    return {
        k: registry.value(cfg, f"{section(c)}.{k}")
        for c in checks
        for k in KEYS.get(c, ())
    }


def unset(check: str, v: dict) -> list[str]:
    """The keys of CHECK, one of VALUES_ONLY, that V leaves blank, dotted; none for any other check."""
    if check not in VALUES_ONLY:
        return []
    return [f"{section(check)}.{k}" for k in KEYS[check] if v.get(k) in registry.FALSY]


def leads_note(n: int) -> str:
    """What a status line says of N lead items (LEAD_COUNT reads it); "" for none."""
    return f" (+{n} lead{'s' if n != 1 else ''})" if n else ""


# --- trackers ---------------------------------------------------------------------------------------------------------

TRACKER = re.compile(r"(?<![\w-])([A-Z][A-Z0-9]{1,11})-(\d{2,7})(?![\w-])")


def tracker_allow(cfg: dict) -> tuple:
    """The tracker-like prefixes that never flag, each the name of a standard, an encoding, a register or a
    product: config `tracker_allow`, the package's (config.defaults.json) while it is empty.
    """
    return tuple(registry.value(cfg, "tracker_allow", registry.FALSY))


def trackers(diff: dict, K: str, allow=None) -> list[dict]:
    """The tracker IDs in DIFF's added lines; ALLOW, the prefixes that never flag (the package's,
    tracker_allow, when it is not given)."""
    allow = set(tracker_allow({}) if allow is None else allow)
    out = []
    for path, rec in sorted(diff.items()):
        if DATA.search(path):
            continue
        for num, text in rec["lines"]:
            for m in TRACKER.finditer(text):
                if m.group(1) not in allow:
                    out.append({"at": f"{rel_path(path, K)}:{num}", "id": m.group(0)})
    return out


# --- env reads and the env doc ----------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def env_read(prefix: str) -> re.Pattern:
    """A read of a variable of PREFIX: getenv / environ.get / environ[...] (not an assignment) / environ.setdefault,
    or a helper whose name says it reads the environment (`_env_flag("<PREFIX>X")`, `env_int(...)`); setenv, putenv,
    unsetenv, delenv and pop write. Group 1 the name, group 2 an assignment."""
    return re.compile(
        r"(?:\b(?:std::)?getenv|\benviron\.get|\benviron\.setdefault|\benviron\s*\[|\benv\.get"
        r"|\b(?!set|put|unset|del|pop)[A-Za-z_]*env[A-Za-z_]*)\s*\(?\s*[\"']("
        + re.escape(prefix)
        + r"[A-Z0-9_]*[A-Z0-9])[\"']"
        r"(\s*\]\s*=(?!=))?"
    )


@functools.lru_cache(maxsize=None)
def doc_name(prefix: str) -> re.Pattern:
    """A name of PREFIX in a doc, or a family of them (`<PREFIX>EXP_*`)."""
    return re.compile(r"\b" + re.escape(prefix) + r"[A-Z0-9_]*[A-Z0-9](?:_\*|\*)?")


def env_reads(diff: dict, K: str, prefix: str) -> list[dict]:
    """The names of PREFIX non-test, non-doc code reads on the PR's added lines: {"name", "at"}, first place each."""
    seen, out = set(), []
    if not prefix:
        return out
    read = env_read(prefix)
    for path, rec in sorted(diff.items()):
        rel = rel_path(path, K)
        if (
            not path.startswith(K + "/")
            or TEST.search(rel)
            or DOC.search(rel)
            or DATA.search(rel)
        ):
            continue
        if not (path.endswith(".py") or CXX.search(path)):
            continue
        for num, text in rec["lines"]:
            if is_comment(path, text):
                continue
            for m in read.finditer(text):
                name = m.group(1)
                if m.group(2) or name in seen:
                    continue
                seen.add(name)
                out.append({"name": name, "at": f"{rel}:{num}"})
    return out


def documented(doc: str, prefix: str) -> tuple[set, list]:
    """The names of PREFIX the env doc gives, and the families it documents with a trailing `*` (`<PREFIX>EXP_*`)."""
    names, fams = set(), []
    for x in doc_name(prefix).findall(doc or ""):
        if x.endswith("*"):
            fams.append(x.rstrip("*").rstrip("_") + "_")
        else:
            names.add(x)
    return names, fams


def envdocs(
    repo: str, head: str, mb: str, K: str, diff: dict, prefix: str, env_doc: str
) -> list[dict]:
    """The reads of env_reads that ENV_DOC (a path under K) at the head does not name and the merge base's code
    lacks."""
    reads = env_reads(diff, K, prefix)
    if not reads:
        return []
    try:
        doc = gitops.git(repo, "show", f"{head}:{K}/{env_doc}")
    except gitops.GitError:
        raise prtree.NotRun(f"no {env_doc} at the head")
    names, fams = documented(doc, prefix)
    left = [
        r
        for r in reads
        if r["name"] not in names and not any(r["name"].startswith(f) for f in fams)
    ]
    if not left:
        return []
    old = _grep_words(repo, mb, K, [r["name"] for r in left])
    return [r for r in left if r["name"] not in old]


def _grep_words(repo: str, rev: str, K: str, words: list[str]) -> set[str]:
    """The `words` that the code (docs aside) at `rev` has, as whole words."""
    args = ["grep", "-h", "-o", "-I", "-w", "-F"] + [
        x for w in words for x in ("-e", w)
    ]
    p = subprocess.run(
        [
            "git",
            "-C",
            repo,
            *args,
            rev,
            "--",
            K + "/",
            f":(exclude){K}/*.md",
            f":(exclude){K}/*.rst",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if p.returncode not in (0, 1):
        raise prtree.NotRun(f"git grep at {rev[:10]}: {p.stderr.strip()[:160]}")
    return set(p.stdout.split())


# --- new tests in no list ---------------------------------------------------------------------------------------------

LISTS = re.compile(r"(^|/)(CMakeLists\.txt|[^/]+\.cmake|[^/]+\.ya?ml)$")


def _folders(folders) -> list[str]:
    return [f.strip("/") for f in folders or () if f.strip("/")]


def _listed_folder(test: str, folders) -> str | None:
    """The folder of FOLDERS a test file (a path under the watched folder) is in, None when it is in none."""
    return next((f for f in _folders(folders) if test.startswith(f + "/")), None)


def new_listed_tests(diff: dict, K: str, folders) -> list[str]:
    """The test files (`test_*.py`) the PR adds in FOLDERS (paths under K, whose tests run only from lists), under
    K."""
    return sorted(
        rel_path(p, K)
        for p, rec in diff.items()
        if rec["new"]
        and p.startswith(K + "/")
        and re.fullmatch(r"(?:.+/)?test_[^/]+\.py", rel_path(p, K))
        and _listed_folder(rel_path(p, K), folders)
    )


def list_text(repo: str, head: str, root: str) -> str:
    """Every CMakeLists.txt, .cmake and YAML file under `root` at the head, as one text."""
    files = [
        f
        for f in gitops.git(
            repo,
            "-c",
            "core.quotepath=false",
            "ls-tree",
            "-r",
            "--name-only",
            head,
            "--",
            root + "/",
        ).splitlines()
        if LISTS.search(f)
    ]
    if not files:
        return ""
    p = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch"],
        capture_output=True,
        timeout=300,
        input="".join(f"{head}:{f}\n" for f in files).encode(),
    )
    return p.stdout.decode("utf-8", "replace")


def unlisted(tests: list[str], text: str, folders) -> list[dict]:
    """The new tests `text` names neither by file name nor by a directory above them, below their folder of
    FOLDERS."""
    out = []
    for t in tests:
        parts = t.split("/")
        if re.search(rf"(?<![\w.-]){re.escape(parts[-1])}(?![\w.-])", text):
            continue
        # A directory names its tests when it ends a path (a quote, a space, a parenthesis, the line's end, or a glob
        # below it): "tests/library/tests/dispatch/gdn", not ".../dispatch/test_other.py".
        top = _listed_folder(t, folders)
        below = len(top.split("/")) + 1 if top else len(parts)
        dirs = [
            "/".join(parts[:i]) for i in range(below, len(parts))
        ]  # <folder>/<sub>[/...]
        if any(
            re.search(
                rf"(?<![\w.-]){re.escape(d)}(?=/?[\\\"'\s)}};]|/?$|/[^\s\"')]*\*)",
                text,
                re.M,
            )
            for d in dirs
        ):
            continue
        out.append({"test": t})
    return out


def testlists(repo: str, head: str, K: str, diff: dict, folders) -> list[dict]:
    tests = new_listed_tests(diff, K, folders)
    if not tests:
        return []
    return unlisted(
        tests, list_text(repo, head, K.rsplit("/", 1)[0] if "/" in K else K), folders
    )


# --- C/C++ getenv -----------------------------------------------------------------------------------------------------

GETENV = re.compile(r"(?<![\w.>])(?:std::|::)?(?:secure_)?getenv\s*\(\s*([^)]*)\)")


def cppenv(diff: dict, K: str) -> list[dict]:
    out = []
    for path, rec in sorted(diff.items()):
        rel = rel_path(path, K)
        if not path.startswith(K + "/") or not CXX.search(path) or TEST.search(rel):
            continue
        for num, text in rec["lines"]:
            if is_comment(path, text):
                continue
            for m in GETENV.finditer(text):
                out.append({"at": f"{rel}:{num}", "what": m.group(1).strip()[:60]})
    return out


# --- the PR title -----------------------------------------------------------------------------------------------------

TITLE_TYPES = (
    "feat",
    "fix",
    "perf",
    "refactor",
    "test",
    "docs",
    "build",
    "ci",
    "chore",
    "style",
    "revert",
)
TITLE = re.compile(
    rf"^(?:{'|'.join(TITLE_TYPES)})(?:\([a-z0-9][a-z0-9/_.,-]*\))?!?: \S"
)


def title_problem(title: str) -> str | None:
    """Why `title` is not a Conventional Commits title, None when it is."""
    if TITLE.match(title):
        return None
    if title[:1].isspace():
        return "it starts with a space"
    m = re.match(r"^([A-Za-z]+)(\([^)]*\))?(!?):", title)
    if not m:
        return f"no `type(scope): ` prefix (types: {', '.join(TITLE_TYPES)})"
    if m.group(1) not in TITLE_TYPES:
        return f"`{m.group(1)}` is not a type ({', '.join(TITLE_TYPES)})"
    if m.group(2) and not re.fullmatch(r"\([a-z0-9][a-z0-9/_.,-]*\)", m.group(2)):
        return f"the scope `{m.group(2)}` is not lower-case words"
    return "no single space and subject after the colon"


def staged_meta(path: str | None) -> tuple[str, str]:
    """The title and the description in a staged meta.md (pr_lines.pr_meta); NotRun when none was given or it has no
    `# PR #N: <title>` line."""
    if not path:
        raise prtree.NotRun("no PR metadata given (--meta)")
    try:
        return pr_meta(pathlib.Path(path).read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        raise prtree.NotRun(f"no `# PR #N: title` line in {path}")


def meta_title(path: str) -> str:
    """The title in a staged meta.md (`# PR #N: <title>`)."""
    return staged_meta(path)[0]


# --- live unanswered threads ------------------------------------------------------------------------------------------


def _login(c: dict) -> str:
    return (c.get("author") or {}).get("login") or "ghost"


def _bot(c: dict) -> bool:
    who = _login(c)
    return (
        (c.get("author") or {}).get("__typename") == "Bot" or who.endswith("[bot]")
    ) and "copilot" not in who.lower()


def unanswered(data: dict, K: str = "") -> list[dict]:
    """The live threads no owner answered, from PR data as followups.read returns it ("author", "commits",
    "threads"): {"reviewer", "where", "url", "at", "replies"}."""
    owners = {data.get("author")} | {
        c.get("login") for c in data.get("commits") or [] if c.get("login")
    }
    out = []
    for t in data.get("threads") or []:
        cs = sorted(t["comments"]["nodes"], key=lambda c: c.get("createdAt") or "")
        if (
            not cs
            or t.get("isResolved")
            or t.get("isOutdated")
            or _bot(cs[0])
            or _login(cs[0]) in owners
        ):
            continue
        if any(_login(c) in owners for c in cs[1:]):
            continue
        path = t.get("path") or "-"
        line = t.get("line") or t.get("originalLine")
        where = rel_path(path, K) + (f":{line}" if line else "")
        out.append(
            {
                "reviewer": _login(cs[0]),
                "where": where,
                "url": cs[0].get("url") or "",
                "at": (cs[0].get("createdAt") or "")[:16],
                "replies": len(cs) - 1,
            }
        )
    return out


def read_threads(slug: str, n: int) -> dict:
    from . import followups, gh

    try:
        return followups.read({"repo": slug}, n)
    except (gh.GhError, KeyError, TypeError) as exc:
        raise prtree.NotRun(f"GitHub not read: {str(exc)[:160]}")


def thread_data(a) -> dict:
    """The PR's threads data as followups.read returns it: the file --threads-json names, else GitHub's (--slug and
    --pr); NotRun when the check was given neither."""
    if getattr(a, "threads_json", None):
        return json.loads(pathlib.Path(a.threads_json).read_text(encoding="utf-8"))
    if getattr(a, "slug", None) and getattr(a, "pr", None):
        return read_threads(a.slug, a.pr)
    raise prtree.NotRun("no thread data (--slug and --pr, or --threads-json)")


# --- leads ------------------------------------------------------------------------------------------------------------

COERCE = re.compile(
    r"\bbool\(\s*(?:req|request|problem|prob|params|kwargs|kw|opts|options)"
    r"\s*(?:\.get\(|\.[A-Za-z_]\w*\s*\)|\[)"
)
TORCH_DEVICE = re.compile(
    r"\btorch\.(?:cuda\.(?:get_device_properties|current_device|get_device_name|device_count|"
    r"get_device_capability|is_available)|version\.hip)\b"
)
GLOB = re.compile(r"\bfile\s*\(\s*GLOB(?:_RECURSE)?\b", re.I)


def _statement(lines: list[tuple[int, str]], i: int) -> str:
    """The CMake command that starts on added line i, to its closing parenthesis (or the end of the hunk's lines)."""
    text, depth, j = "", 0, i
    while j < len(lines) and (j == i or lines[j][0] == lines[j - 1][0] + 1):
        seg = re.sub(r"#.*", "", lines[j][1])
        text += " " + seg
        depth += seg.count("(") - seg.count(")")
        if depth <= 0 and "(" in text:
            break
        j += 1
    return text


def peerleads(diff: dict, K: str, library_code=()) -> list[dict]:
    """The leads in DIFF: the Python ones in the non-test code of LIBRARY_CODE (folders under K, none by default), the
    CMake one anywhere."""
    out = []
    code = tuple(f + "/" for f in _folders(library_code))
    for path, rec in sorted(diff.items()):
        rel = rel_path(path, K)
        lines = rec["lines"]
        if (
            path.endswith(".py")
            and path.startswith(K + "/")
            and rel.startswith(code)
            and not TEST.search(rel)
            and "/examples/" not in rel
        ):
            for num, text in lines:
                if is_comment(path, text):
                    continue
                if COERCE.search(text):
                    out.append(
                        {
                            "kind": "coercion",
                            "at": f"{rel}:{num}",
                            "text": text.strip()[:110],
                        }
                    )
                if TORCH_DEVICE.search(text):
                    out.append(
                        {
                            "kind": "torch device query",
                            "at": f"{rel}:{num}",
                            "text": text.strip()[:110],
                        }
                    )
        if path.endswith(("CMakeLists.txt", ".cmake")):
            for i, (num, text) in enumerate(lines):
                if GLOB.search(re.sub(r"#.*", "", text)):
                    stmt = _statement(lines, i)
                    if "CONFIGURE_DEPENDS" not in stmt.upper() and not re.search(
                        r"\$\{[^}]*configure_depends[^}]*\}", stmt, re.I
                    ):
                        out.append(
                            {
                                "kind": "file(GLOB) without CONFIGURE_DEPENDS",
                                "at": f"{rel}:{num}",
                                "text": text.strip()[:110],
                            }
                        )
    return out


# --- line rules: each item {"at": "<path>:<line>", "what": ...} ------------------------------------------------------

# A literal that holds the separator is never one of split()'s pieces: `"_dg" not in name.split("_")` is always true.
SPLIT_TAUT = re.compile(
    r"""(["'])([^"'\\\n]*)\1\s+(not\s+)?in\s+[\w.\[\]()]+\.split\("""
    r"""\s*(?:(["'])([^"'\\\n]+)\4)?\s*\)"""
)


def splittaut(diff: dict, K: str) -> list[dict]:
    out = []
    for path, rec in sorted(diff.items()):
        if not path.endswith(".py"):
            continue
        for num, text in rec["lines"]:
            if is_comment(path, text):
                continue
            for m in SPLIT_TAUT.finditer(text):
                lit, neg, sep = m.group(2), m.group(3), m.group(5)
                if sep is not None and sep not in lit:
                    continue
                if sep is None and lit and not any(c.isspace() for c in lit):
                    continue
                what = (
                    f"no piece of .split({sep!r})"
                    if sep is not None
                    else "no piece of .split()"
                )
                out.append(
                    {
                        "at": f"{rel_path(path, K)}:{num}",
                        "what": f"`{m.group(0)}` is always "
                        f"{'true' if neg else 'false'}: {what} can hold {lit!r}",
                    }
                )
    return out


# A test that imports a sibling test module by its bare name: pytest's importlib mode (library/ and platform/ tests)
# does not put the test's directory on sys.path, so it resolves only when the file or a conftest.py beside it inserts it
# (a bare sibling import that collects here can fail in another lane).
SIBLING = re.compile(
    r"^\s*(?:from\s+(test_\w+|conftest)\s+import\b|import\s+(test_\w+|conftest)\b)"
)
OWN_DIR = re.compile(
    r"Path\(\s*__file__\s*\)(?:\.resolve\(\))?\.parent(?![\w.\[])"
    r"|os\.path\.dirname\(\s*(?:os\.path\.(?:abspath|realpath)\(\s*)?__file__\s*\)?\s*\)"
)
PATH_EDIT = re.compile(r"\bsys\.path\.(?:insert|append)\(")


def sibimports(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    cands = []
    for path, rec in sorted(diff.items()):
        if not path.endswith(".py") or not PY_TEST.search(path):
            continue
        d = path.rsplit("/", 1)[0] if "/" in path else ""
        for num, text in rec["lines"]:
            m = SIBLING.match(text)
            if m:
                cands.append((path, d, num, m.group(1) or m.group(2), text.strip()))
    if not cands:
        return []
    t = file_texts(
        repo,
        head,
        [p for p, *_ in cands]
        + [in_dir(d, "conftest.py") for _, d, *_ in cands]
        + [in_dir(d, f"{mod}.py") for _, d, _, mod, _ in cands],
    )
    out = []
    for path, d, num, mod, text in cands:
        conf = t.get(in_dir(d, "conftest.py")) or ""
        if (
            t.get(in_dir(d, f"{mod}.py")) is None
            or PATH_EDIT.search(t.get(path) or "")
            or (PATH_EDIT.search(conf) and OWN_DIR.search(conf))
        ):
            continue
        out.append(
            {
                "at": f"{rel_path(path, K)}:{num}",
                "what": f"`{text[:90]}`: {mod}.py is a sibling, and neither the "
                "file nor a conftest.py beside it puts the directory on sys.path (pytest --import-mode=importlib)",
            }
        )
    return out


# Workload sizes in a kernel's name (the peer-review rules §C.3, name by operation): `..._M32N48K128`, and the f-string that
# makes it.
WORKLOAD = re.compile(
    r"(?<![A-Za-z0-9])M\d{2,}_?N\d{2,}_?K\d{2,}(?!\d)"
    r"|(?<![A-Za-z0-9])[mM]\d{2,}_[nN]\d{2,}_[kK]\d{2,}(?!\d)|M\{[^{}]+\}_?N\{[^{}]+\}_?K\{[^{}]+\}"
)


def workload(diff: dict, K: str) -> list[dict]:
    out = []
    for path, rec in sorted(diff.items()):
        rel = rel_path(path, K)
        if not path.startswith(K + "/") or is_doc(rel):
            continue
        golden = "golden" in rel
        for num, text in rec["lines"]:
            if not (golden or "name" in text.lower()) or is_comment(path, text):
                continue
            m = WORKLOAD.search(text)
            if m:
                out.append(
                    {
                        "at": f"{rel}:{num}",
                        "what": f"`{m.group(0)}` in a kernel name: {text.strip()[:100]}",
                    }
                )
    return out


# Pull-request references in any committed file the PR adds lines to (the operator's repo rule: the repo states
# generalized facts, never a ledger of history or of particular cases): `#1234`, `#567`, `PR #89`,
# `<repo>#123` (the watched repository's name), `/pull/1234`, in code, comments, docstrings and docs alike. Data files
# are not read; tracker IDs are the trackers check's.
PRREF = (
    r"\bPR\s?#\d{3,5}\b|\bPR\s?\d{4,5}\b|(?<![\w/&#])#[1-9]\d{3,4}\b|/pull/\d{3,5}\b"
)


@functools.lru_cache(maxsize=None)
def prref(repo_name: str) -> re.Pattern:
    """PRREF, and `<REPO_NAME>#<n>` when REPO_NAME is not blank."""
    return re.compile(
        (r"(?<![\w.-])" + re.escape(repo_name) + r"#\d+|" if repo_name else "") + PRREF
    )


def prnumbers(diff: dict, K: str, slug: str = "") -> list[dict]:
    """The pull-request references in DIFF's added lines; SLUG, the watched repository (<org>/<repo>)."""
    out = []
    ref = prref((slug or "").rsplit("/", 1)[-1])
    for path, rec in sorted(diff.items()):
        if DATA.search(path):
            continue
        for num, text in rec["lines"]:
            m = ref.search(text)
            if m:
                out.append(
                    {
                        "at": f"{rel_path(path, K)}:{num}",
                        "what": f"`{m.group(0)}`: {text.strip()[:100]}",
                    }
                )
    return out


# Measured timings and speedups in source comments and docstrings (platform/AGENTS.md: source comments stay
# qualitative). A parameter (a timeout, a default, a gap, a bound) is not a measurement.
PERF_REL = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s?[-–]\s?\d+(?:\.\d+)?)?\s?(?:%|x|×)\s+(?:faster|slower|slowdowns?|speed-?ups?|quicker|"
    r"better|worse|regressions?|improvements?|gains?|wins?)\b"
    r"|\b\d+(?:\.\d+)?\s?%\s+(?:fewer|less|lower)\b"
    r"|\b(?:faster|slower|speed-?up|regression|improvement|gain)\s+(?:of|by)\s+(?:~|about\s+)?\d+"
    r"(?:\.\d+)?\s?(?:%|x|×)",
    re.I,
)
PERF_RATE = re.compile(
    r"(?<![\w.])~?\d+(?:\.\d+)?\s?(?:[TGM]FLOP/?s|[TGM]FLOPS|[KMGT]i?B/s|tok(?:ens)?/s)(?![\w/])"
)
PERF_TIME = re.compile(
    r"(?<![\w.:{%$/#-])(?:~|≈)?\d+(?:\.\d+)?\+?\s?"
    r"([uµn]s|usecs?|ms|msecs?|seconds?|secs?|minutes?|mins?|hours?|s|h)(?![\w/]|\.\.|\s*[+*^(])"
)
PERF_PHRASE = re.compile(
    r"\b(?:well\s+)?under\s+(?:a|one)\s+(?:second|millisecond)\b"
    r"|\b(?:a few\s+|several\s+)?(?:tens|hundreds?|thousands?)(?:\s+of)?\s+"
    r"(?:micro|milli|nano)seconds\b",
    re.I,
)
PERF_CUE = re.compile(
    r"~|≈|\b(?:about|around|roughly|approx\w*|takes?|took|costs?|spends?|spent|measured|"
    r"per (?:call|card|run|launch|iteration|step|shard))\b",
    re.I,
)
PERF_PARAM = re.compile(
    r"time-?out|\blimit|budget|deadline|\bcap(?:s|ped)?\b|\bgaps?\b|\bidle\b|sleep|\bwait|interval|"
    r"\bpoll|retr(?:y|ies)|backoff|default|threshold|at most|up to|no more than|"
    r"\bmax(?:imum)?\b|\bbelow\b|\bbound|\bcron\b|\bTTL\b|expir|\bevery\b|warm-?up",
    re.I,
)
PERF_TESTS = re.compile(
    r"(^|/)tests?/|(^|/)test_[^/]*$|_test\.[a-z]+$|(^|/)conftest\.py$"
)
# A measurement's verdict in words, no figure: a measuring word and a comparison or a bar's verdict in one sentence.
PERF_MEASURED = re.compile(
    r"\b(?:measured|benchmarked|profiled|timed(?![\s-]+out))\b", re.I
)
PERF_VERDICT = re.compile(
    r"\b(?:faster|slower|quicker|speed-?ups?|slow-?downs?|regress(?:es|ed)|outperform(?:s|ed)?|"
    r"(?:pass(?:es|ed)?|fail(?:s|ed)?|meets|met|miss(?:es|ed)?|clear(?:s|ed)?)\s+the\s+(?:speed|perf\w*)\s+bar)\b",
    re.I,
)
SENTENCE_END = re.compile(r"[.!?;](?:\s|$)")


def perf_verdict(text: str) -> str | None:
    """The words of a sentence of TEXT that give a measurement's verdict (a measuring word and a comparison or a bar's
    verdict), None when no sentence does."""
    for part in SENTENCE_END.split(text):
        m, v = PERF_MEASURED.search(part), PERF_VERDICT.search(part)
        if m and v:
            a, b = sorted((m, v), key=lambda x: x.start())
            span = part[a.start() : b.end()]
            return span if len(span) <= 40 else f"{a.group(0)} … {b.group(0)}"
    return None


def perf_claim(text: str) -> str | None:
    """The measured timing or speedup a comment states, None when it states none."""
    m = PERF_REL.search(text) or PERF_RATE.search(text)
    if m:
        return m.group(0)
    if PERF_PARAM.search(text):
        return None
    m = PERF_PHRASE.search(text)
    if m:
        return m.group(0)
    for m in PERF_TIME.finditer(text):
        if m.group(1) in ("s", "h", "min", "mins") and not PERF_CUE.search(text):
            continue
        return m.group(0).strip()
    return None


def perf_word_verdict(text: str) -> str | None:
    """A measurement's verdict in words a comment states with no figure (perf_verdict where perf_claim finds none)."""
    return None if perf_claim(text) else perf_verdict(text)


def perf_record(text: str) -> str | None:
    """A measured result a comment records, in figures or in words."""
    return perf_claim(text) or perf_verdict(text)


# A figure on a line the PR keeps is carried forward when the PR edits the comment around it (platform/AGENTS.md): a
# line of the same comment block (a run of whole comment lines and docstring lines) within KEPT_LINES of a line the PR
# adds to it. A measured result the PR deletes is a lead when code it changes lies within KEPT_LINES of it.
KEPT_LINES = 5


def kept_lines(path: str, rows: list[str], ds: set[int], added: set[int]) -> set[int]:
    """The lines of PATH (ROWS its text, DS its docstring lines) the PR keeps within KEPT_LINES of a line it adds
    (ADDED) to the same comment block."""
    blocks: list[list[int]] = []
    for n, row in enumerate(rows, 1):
        if n in ds or is_comment(path, row):
            if blocks and blocks[-1][-1] == n - 1:
                blocks[-1].append(n)
            else:
                blocks.append([n])
    out: set[int] = set()
    for block in blocks:
        new = [n for n in block if n in added]
        out.update(
            n
            for n in block
            if n not in added and any(abs(n - a) <= KEPT_LINES for a in new)
        )
    return out


def perf_claims(
    path: str,
    rows: list[tuple[int, str]],
    ds: set[int],
    claim_of: typing.Callable[[str], str | None] = perf_claim,
) -> list[tuple[int, str, str]]:
    """(line, text, claim) for each of PATH's ROWS ((line, text) in order; DS its docstring lines) whose comment or
    docstring part states a claim (CLAIM_OF: a measured figure by default); a claim wrapped over two lines counts on
    the second, and a line after a claim does not wrap with it.
    """
    out = []
    prev = (0, "")
    for num, text in rows:
        prose = text if num in ds else comment_part(path, text)
        claim = claim_of(prose) if prose else None
        if (
            not claim
            and prose
            and prev[0] == num - 1
            and prev[1]
            and not claim_of(prev[1])
        ):
            # A claim wrapped over two lines ("At a few hundred" / "microseconds each").
            claim = claim_of(prev[1].strip()[-60:] + " " + prose.strip().lstrip("#/* "))
        if claim:
            out.append((num, text, claim))
        prev = (num, "" if claim else prose)
    return out


def _perf_files(diff: dict, K: str, key: str) -> list[str]:
    """The PR's source files under K, tests and documents aside, that it adds lines to (KEY "lines") or removes lines
    from (KEY "removed")."""
    return [
        p
        for p, rec in sorted(diff.items())
        if rec.get(key)
        and p.startswith(K + "/")
        and CODE.search(p)
        and not PERF_TESTS.search(rel_path(p, K))
        and not is_doc(rel_path(p, K))
    ]


def perfnotes(
    repo: str,
    head: str,
    diff: dict,
    K: str,
    claim_of: typing.Callable[[str], str | None] = perf_claim,
) -> list[dict]:
    """An item per claim (CLAIM_OF: a measured figure by default) in a comment or docstring line the PR adds, or keeps
    near one it adds to the same comment (kept_lines)."""
    files = _perf_files(diff, K, "lines")
    t = file_texts(repo, head, files)
    out = []
    for path in files:
        src = t.get(path) or ""
        rows = src.split("\n")
        ds = docstring_lines(src) if path.endswith(".py") else set()
        added = dict(diff[path]["lines"])
        kept = kept_lines(path, rows, ds, set(added))
        lines = [
            (n, added[n] if n in added else rows[n - 1])
            for n in sorted({*added, *kept})
        ]
        out += [
            item(
                path,
                K,
                n,
                f"`{claim}`{', kept in a comment the PR edits' if n in kept else ''}: {text.strip()[:100]}",
            )
            for n, text, claim in perf_claims(path, lines, ds, claim_of)
        ]
    return out


def perfverdicts(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """A lead per measurement's verdict in words, with no figure (perf_word_verdict), on the lines perfnotes reads."""
    return perfnotes(repo, head, diff, K, perf_word_verdict)


def _head_line(n: int, removed: list[int], added: list[int]) -> int:
    """Where the merge base's line N lies at the head: N less the lines removed above it, plus the lines added above
    it (REMOVED and ADDED: sorted line numbers at the merge base and at the head)."""
    q = n - sum(1 for m in removed if m < n)
    for a in added:
        if a > q:
            break
        q += 1
    return q


def perfrecords(repo: str, mb: str, head: str, diff: dict, K: str) -> list[dict]:
    """A lead per comment or docstring line the PR deletes that recorded a measured result (perf_record: in figures or
    in words), with a code line the PR changes within KEPT_LINES of it, unless the PR adds the same line elsewhere (a
    move).
    """
    files = [p for p in _perf_files(diff, K, "removed") if old_path(p, diff[p])]
    if not files:
        return []
    was = file_texts(repo, mb, [old_path(p, diff[p]) for p in files])
    now = file_texts(repo, head, files)
    readded = {" ".join(t.split()) for rec in diff.values() for _, t in rec["lines"]}
    out = []
    for path in files:
        rec = diff[path]
        base = old_path(path, rec)
        py = path.endswith(".py")
        old_ds = docstring_lines(was.get(base)) if py else set()
        new_ds = docstring_lines(now.get(path)) if py else set()
        gone, new = sorted(rec["removed"]), sorted(rec["lines"])
        code_old = [
            n
            for n, t in gone
            if t.strip() and n not in old_ds and not is_comment(path, t)
        ]
        code_new = [
            n
            for n, t in new
            if t.strip() and n not in new_ds and not is_comment(path, t)
        ]
        at_old, at_new = [n for n, _ in gone], [n for n, _ in new]
        for n, text, claim in perf_claims(path, gone, old_ds, perf_record):
            if " ".join(text.split()) in readded:
                continue
            here = _head_line(n, at_old, at_new)
            if any(abs(m - n) <= KEPT_LINES for m in code_old) or any(
                abs(m - here) <= KEPT_LINES for m in code_new
            ):
                out.append(
                    {
                        "at": f"{rel_path(base, K)}:{n} (merge base)",
                        "what": f"deleted `{claim}`, a measured result, beside changed code: {text.strip()[:100]}",
                    }
                )
    return out


# A layer must not reach into a layer above it (the home repository's peer-review rules §E.1: library -> platform, one
# way). A rule of the key layers: {"from": the folder under the watched folder whose files must not reach, "to": the
# folder they must not reach into, "packages": the Python packages of that folder (a name ending in * is a prefix),
# "bare": those of them whose bare `import <name>` counts too (a bare import of a common name may be a module beside
# the importing file), "paths": the folders under it whose quoted paths are edges (all of them while it is empty),
# "ignore": text that marks a line as no edge, such as an install layout's paths}. An edge is in a line's code, never in
# a comment, a docstring or other string text: an import statement of one of the packages (`from <package>[.<module>]
# import`, `import <package>.<module>`, and `import <package>` for the bare ones); or a sys.path edit naming the folder,
# a path into ../<to>/ (`os.path.join(here, "..", "<to>")` too) or a quoted <to>/<dir>/ path of one of those folders.
# Each names a target (the package, or <to>/<dir>); a line flags when its file did not reach that target at the merge
# base (develop's edges are develop's).
class Layer(typing.NamedTuple):
    source: str
    target: str
    packages: (
        re.Pattern
    )  # a top-level module name of the folder's packages (the bare ones included)
    bare: re.Pattern | None  # one whose bare import counts too; None for none
    paths: re.Pattern  # a sys.path edit naming the folder, or a path into it
    ignore: tuple


def _package_names(names) -> re.Pattern | None:
    """A layers rule's package names (a name ending in * is a prefix) as one pattern of a whole name; None for none."""
    names = [str(x) for x in names or () if str(x).strip("*")]
    return (
        re.compile(
            "|".join(
                re.escape(x[:-1]) + r"\w*" if x.endswith("*") else re.escape(x)
                for x in names
            )
        )
        if names
        else None
    )


def layer(rule: dict) -> Layer:
    """A rule of the key layers, compiled; ValueError when it lacks its folders or packages."""
    source, target = (
        str(rule.get("from") or "").strip("/"),
        str(rule.get("to") or "").strip("/"),
    )
    if not source or not target or _package_names(rule.get("packages")) is None:
        raise ValueError(f"a layers rule needs from, to and packages: {rule!r}")
    t = re.escape(target)
    dirs = (
        "|".join(re.escape(str(x).strip("/")) for x in rule.get("paths") or ())
        or r"\w+"
    )
    paths = re.compile(
        rf"sys\.path\.(?:insert|append)\([^)]*{t}|[\"'/]\.\./(?:\.\./)*{t}/"
        rf"|[\"']\.\.[\"']\s*,\s*[\"']{t}[\"']|\$\{{[^}}]*\}}/{t}/"
        rf"|[\"']{t}/(?:{dirs})/"
    )
    return Layer(
        source,
        target,
        _package_names(list(rule.get("packages")) + list(rule.get("bare") or ())),
        _package_names(rule.get("bare")),
        paths,
        tuple(rule.get("ignore") or ()),
    )


def reach(path: str, line: str, lay: Layer) -> dict[str, str]:
    """What a line of PATH reaches in LAY's folder (the comment above Layer), each target with the text that reaches
    it; {} for none. String text and comments are not read: the imports are read in the line's code (code_part), the
    paths in the line up to its trailing comment."""
    if any(x in line for x in lay.ignore):
        return {}
    code = code_part(path, line)
    out: dict[str, str] = {}
    for mod, frm in py_imports(code):
        top = mod.split(".")[0]
        if lay.packages.fullmatch(top) and (
            frm or "." in mod or bool(lay.bare and lay.bare.fullmatch(top))
        ):
            out.setdefault(top, f"from {mod} import" if frm else f"import {mod}")
    raw = line[: len(code)]
    m = lay.paths.search(raw)
    if m:
        to = re.escape(lay.target)
        dirs = re.findall(rf"(?<![\w-]){to}/(\w+)", raw) + re.findall(
            rf"[\"']{to}[\"']\s*,\s*[\"'](\w+)[\"']", raw
        )
        for d in dirs or [""]:
            out.setdefault(f"{lay.target}/{d}" if d else lay.target, m.group(0).strip())
    return out


def _reached(path: str, text: str | None, lay: Layer) -> set[str]:
    """What a file's text reaches in LAY's folder, its string text left out."""
    prose = string_lines(text) if path.endswith(".py") else set()
    return {
        x
        for n, ln in enumerate((text or "").split("\n"), 1)
        if n not in prose
        for x in reach(path, ln, lay)
    }


def backedges(repo: str, mb: str, head: str, diff: dict, K: str, layers) -> list[dict]:
    """The new back-edges of LAYERS (the key's rules) in DIFF."""
    cands = []
    for lay in map(layer, layers or ()):
        for path, rec in sorted(diff.items()):
            rel = rel_path(path, K)
            if (
                not rel.startswith(lay.source + "/")
                or not path.startswith(K + "/")
                or is_doc(rel)
                or DATA.search(rel)
            ):
                continue
            hits = [(n, t) for n, t in rec["lines"] if reach(path, t, lay)]
            if hits:
                cands.append((lay, path, old_path(path, rec), hits))
    if not cands:
        return []
    base = file_texts(repo, mb, [old for _, _, old, _ in cands])
    now = file_texts(repo, head, [p for _, p, _, _ in cands if p.endswith(".py")])
    out = []
    for lay, path, old, hits in cands:
        had = _reached(old, base.get(old), lay) if old else set()
        prose = string_lines(now.get(path)) if path.endswith(".py") else set()
        for n, t in hits:
            got = reach(path, t, lay)
            new = sorted(set(got) - had)
            if new and n not in prose:
                out.append(
                    {
                        "at": f"{rel_path(path, K)}:{n}",
                        "what": f"reaches {', '.join(new)} (`{got[new[0]]}`): {t.strip()[:100]}",
                    }
                )
    return out


# An interface's ABI version string (a dispatch family's `abi_version="…/v1"`, `<FAMILY>_ABI_VERSION`) names its
# layout (its kernarg list): a code line that changes the layout with the string untouched keeps a stale ABI. The key
# abi: {"version": a regular expression of the names that hold the string, "layout": one of the code lines that make
# the layout}. A lower-case field set to a name (`abi_version=FAMILY_ABI`) names the constant that holds the string.
def abi_patterns(abi: dict) -> tuple[re.Pattern, re.Pattern]:
    """The key abi's (version assignments, layout lines); ValueError when it lacks either."""
    version, lay = str(abi.get("version") or ""), str(abi.get("layout") or "")
    if not version or not lay:
        raise ValueError(f"the key abi needs version and layout: {abi!r}")
    return (
        re.compile(rf"^\s*(?P<name>{version})\s*[:=](?!=)\s*(?P<value>\w*)", re.M),
        re.compile(lay),
    )


def abiversion(
    repo: str, mb: str, head: str, diff: dict, K: str, abi: dict
) -> list[dict]:
    """The files in DIFF whose layout lines changed with their ABI version string kept (ABI, the key's value)."""
    const, kernarg = abi_patterns(abi)
    cands = [
        p
        for p, rec in sorted(diff.items())
        if p.startswith(K + "/")
        and not rec["new"]
        and (p.endswith(".py") or CXX.search(p))
        and not TEST.search(rel_path(p, K))
        and any(kernarg.search(t) for _, t in rec["lines"] + rec.get("removed", []))
    ]
    if not cands:
        return []
    now = file_texts(repo, head, cands)
    was = file_texts(repo, mb, [diff[p].get("old") or p for p in cands])
    added = "\n".join(t for rec in diff.values() for _, t in rec["lines"])
    out = []
    for path in cands:
        consts = [
            (m.group("name"), m.group("value"))
            for m in const.finditer(now.get(path) or "")
        ]
        if not consts:
            continue
        names = {c for c, _ in consts} | {
            v for c, v in consts if c.islower() and v and not v[0].isdigit()
        }
        if any(re.search(rf"\b{re.escape(c)}\s*[:=](?!=)", added) for c in names):
            continue  # bumped (here, or where the string is defined)
        rec = diff[path]
        code = code_lines(path, rec["lines"], now.get(path)) + code_lines(
            path, rec.get("removed", []), was.get(rec.get("old") or path)
        )
        kern = [(n, t) for n, t in code if kernarg.search(t)]
        if kern:
            n, t = min(kern)
            out.append(
                {
                    "at": f"{rel_path(path, K)}:{n}",
                    "what": f"{len(kern)} kernarg or signature code line"
                    f"{'s' * (len(kern) != 1)} changed (`{t.strip()[:70]}`) and {', '.join(sorted(names))} kept",
                }
            )
    return out


# A fixed C array filled through a running index at more write sites than it has slots, more so than at the merge base
# (13 flags written into a 12-slot array, say). A moved file is compared with its old path.
ARRAY_DECL = re.compile(
    r"(?<![\w.])(?!(?:return|delete|case|goto|else|sizeof|throw)\b)(?:const\s+)?[\w:]+"
    r"(?:\s*\*\s*|\s+)(\w+)\s*\[\s*(\d+)\s*\]\s*(?:=\s*\{[^;]*\})?\s*;"
)


def _blocks(src: str) -> list[tuple[int, str]]:
    """The top-level brace blocks of a C/C++ source (function bodies, roughly): (offset, text)."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(src):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append((start, src[start : i + 1]))
                start = None
    return out


def over_written(src: str | None) -> dict[tuple[str, str], tuple[int, int, int]]:
    """(array, index) -> (slots, write sites, line) for each fixed array written through a running index at more sites
    than it has slots, with no bound check of the index in its block."""
    res = {}
    for off, body in _blocks(src or ""):
        for m in ARRAY_DECL.finditer(body):
            name, n = m.group(1), int(m.group(2))
            if not 0 < n <= 64:
                continue
            writes = re.findall(
                rf"\b{name}\s*\[\s*(\w+)\s*(?:\+\+)?\s*\]\s*=(?!=)", body
            )
            for v, c in collections.Counter(
                w for w in writes if not w.isdigit()
            ).items():
                if c <= n or not re.search(
                    rf"\b{v}\s*\+\+|\+\+\s*{v}\b|\b{v}\s*\+=\s*1\b", body
                ):
                    continue
                bound = rf"(?:{n}\b|sizeof|std::size|\w*(?:MAX|CAP|COUNT)\w*)"
                if re.search(rf"\b{v}\s*(?:<|>=)\s*(?:\(\s*\w+\s*\)\s*)?{bound}", body):
                    continue
                res[(name, v)] = (n, c, (src or "")[: off + m.start()].count("\n") + 1)
    return res


def write_sites(
    repo: str, mb: str, diff: dict, K: str, now: dict[str, str]
) -> list[dict]:
    """over_written on the PR's files NOW (path -> head text), each against its text at the merge base (a moved
    file's old path, or an added file's one namesake under K): an array the PR writes further past its slots than the
    merge base did."""
    hot = {p: over_written(t) for p, t in now.items()}
    hot = {p: h for p, h in hot.items() if h}
    if not hot:
        return []
    olds = {p: old_path(p, diff[p]) for p in hot}
    missing = [p for p, o in olds.items() if not o]
    if (
        missing
    ):  # an added file git did not pair with a move: the merge base's one file of that name, if any
        tree = gitops.git(
            repo,
            "-c",
            "core.quotepath=false",
            "ls-tree",
            "-r",
            "--name-only",
            mb,
            "--",
            K + "/",
        ).split("\n")
        by: dict[str, list[str]] = {}
        for f in tree:
            by.setdefault(f.rsplit("/", 1)[-1], []).append(f)
        for p in missing:
            same = by.get(p.rsplit("/", 1)[-1], [])
            olds[p] = same[0] if len(same) == 1 else None
    was = file_texts(repo, mb, [o for o in olds.values() if o])
    out = []
    for path, h in hot.items():
        base = over_written(was.get(olds[path])) if olds[path] else {}
        for (name, v), (n, c, line) in sorted(h.items()):
            b = base.get((name, v))
            if b and c - n <= b[1] - b[0]:
                continue
            out.append(
                {
                    "at": f"{rel_path(path, K)}:{line}",
                    "what": f"{name}[{n}] is written at {c} sites through {v}"
                    + (f" ({b[1]} sites into [{b[0]}] at the merge base)" if b else "")
                    + ", with no bound check",
                }
            )
    return out


# A loop that indexes a fixed array (a C array, or a std::array of a number or constexpr size, through an alias too)
# up to a bound the spec sets: a spec field (`spec.n`, `cfg->tiles`), or a name or member assigned one, or one
# assigned such a name, and not clamped (std::min, std::clamp). A spec larger than the array writes past it, unless a
# comparison of the bound, or of a name or field it is made from, with a number of 2 or more, a size or constant, or a
# *max*/*cap*/*limit* name bounds it in the unit: the PR's changed C/C++ files of one folder and the headers they
# include from there. An array is the one its use sees: declared in the loop's function, a parameter of it, or outside
# every function (a member, a global).
CONSTEXPR = re.compile(
    r"\bconstexpr\s+(?:static\s+)?(?:const\s+)?[\w:]+\s+(\w+)\s*=\s*(\d+)\s*;"
)
SPEC_SEED = re.compile(
    r"\b(?:spec|cfg|config|conf|params?|problem|desc|descriptor|options|opts)\b\s*(?:\.|->)"
    r"|\(\s*&?\s*(?:spec|cfg|config|params?|problem)\s*[,)]"
)
CLAMPED = re.compile(r"\b(?:min|clamp)\s*\(|&&|\?")
ASSIGN = re.compile(r"(?<![\w.>])(?:\w+\s*(?:\.|->)\s*)*(\w+)\s*=(?!=)\s*([^;{}]+);")
FOR_LOOP = re.compile(
    r"\bfor\s*\(\s*(?:[\w:]+\s+)*(\w+)\s*=\s*[^;]*;\s*(\w+)\s*<=?\s*([^;]+);"
)
INDEXED = re.compile(r"\b(\w+)\s*((?:\[[^\[\]]*\]\s*)+)")
QUOTED_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
# What may stand between a function's parameter list and its body: qualifiers, a trailing return type, and a
# constructor's member initialisers (their last `)` ends the match too).
BODY_START = re.compile(
    r"\)\s*(?:(?:const|noexcept|override|final|mutable|volatile|&&?)\s*)*(?:->\s*[\w:<>,\s*&]+)?$"
)


class ArrayDecl(typing.NamedTuple):
    """A fixed array's declaration: its file, offset and name, its sizes (outer first), and the function body it is
    seen in ((start, end) offsets; None outside every function)."""

    path: str
    offset: int
    name: str
    sizes: list[int]
    scope: tuple[int, int] | None


def constants(texts: typing.Iterable[str]) -> dict[str, int]:
    """name -> value of the integer constexpr constants blanked C/C++ TEXTS define."""
    return {m.group(1): int(m.group(2)) for t in texts for m in CONSTEXPR.finditer(t)}


def function_bodies(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of the function bodies of blanked C/C++ TEXT: a brace block outside every other function
    body that follows a parameter list's `)` (BODY_START)."""
    out: list[tuple[int, int]] = []
    stack: list[tuple[bool, int]] = (
        []
    )  # each open brace: whether it opens a function body, and where
    for i, ch in enumerate(text):
        if ch == "{":
            body = not any(b for b, _ in stack) and bool(
                BODY_START.search(text[max(0, i - 200) : i])
            )
            stack.append((body, i))
        elif ch == "}" and stack:
            body, start = stack.pop()
            if body:
                out.append((start, i))
    return sorted(out)


def _std_array(
    text: str, i: int, consts: dict[str, int]
) -> tuple[list[int], int] | None:
    """The sizes of the std::array whose `<` is TEXT[i] (its own, then a nested std::array's) and the offset after its
    `>`; None when its size is no number or constant of CONSTS."""
    depth, j, start, parts = 0, i, i + 1, []
    while j < len(text):
        if text[j] == "<":
            depth += 1
        elif text[j] == ">":
            depth -= 1
            if depth == 0:
                parts.append(text[start:j])
                break
        elif text[j] == "," and depth == 1:
            parts.append(text[start:j])
            start = j + 1
        j += 1
    if depth or len(parts) != 2:
        return None
    size = parts[1].strip()
    n = int(size) if size.isdigit() else consts.get(size)
    if not n:
        return None
    inner = re.match(r"\s*std::array\s*(<)", parts[0])
    got = _std_array(parts[0], inner.start(1), consts) if inner else None
    return [n] + (got[0] if got else []), j + 1


def _scope(
    text: str, offset: int, after: str, bodies: list[tuple[int, int]]
) -> tuple[int, int] | None | bool:
    """The function body a declaration at OFFSET is seen in: the body around it, or the body after it for a parameter
    (AFTER is `,` or `)`) of a definition; None outside every function; False for a parameter of a declaration only.
    """
    for start, end in bodies:
        if start < offset < end:
            return (start, end)
    if after in ",)":
        nxt = next((b for b in bodies if b[0] > offset), None)
        return nxt if nxt and ";" not in text[offset : nxt[0]] else False
    return None


def fixed_arrays(files: dict[str, str]) -> list[ArrayDecl]:
    """The fixed arrays the blanked C/C++ FILES (path -> text) declare: C arrays, std::arrays, the variables, members
    and parameters of a std::array alias (`using Acc = std::array<V, 4>`, a typedef too), and an `auto` taken from a
    function that returns one."""
    consts = constants(files.values())
    aliases: dict[str, list[int]] = {}
    returns: dict[str, list[int]] = {}
    found: list[tuple[str, int, str, list[int], str]] = []
    for path, t in files.items():
        for m in ARRAY_DECL.finditer(t):
            if int(m.group(2)):
                found.append((path, m.start(1), m.group(1), [int(m.group(2))], ";"))
        for m in re.finditer(r"std::array\s*<", t):
            got = _std_array(t, m.end() - 1, consts)
            if not got:
                continue
            before = t[max(0, m.start() - 80) : m.start()]
            alias = re.search(r"\busing\s+(\w+)\s*=\s*(?:const\s+)?$", before)
            name = re.match(r"\s*&?\s*(\w+)\s*([;{=,)\[(])", t[got[1] :])
            if alias:
                aliases[alias.group(1)] = got[0]
            elif name and re.search(r"\btypedef\s+(?:const\s+)?$", before):
                aliases[name.group(1)] = got[0]
            elif name and name.group(2) == "(":
                returns[name.group(1)] = got[0]
            elif name:
                found.append(
                    (path, got[1] + name.start(1), name.group(1), got[0], name.group(2))
                )
    if aliases:
        alt = "|".join(map(re.escape, aliases))
        for path, t in files.items():
            for m in re.finditer(
                rf"\b({alt})\s*&?\s+(?:\w+::)*(\w+)\s*([(;{{=,)\[])", t
            ):
                if m.group(3) == "(":
                    returns[m.group(2)] = aliases[m.group(1)]
                else:
                    found.append(
                        (path, m.start(2), m.group(2), aliases[m.group(1)], m.group(3))
                    )
    for path, t in files.items() if returns else ():
        for m in re.finditer(r"\bauto\s*&?\s*(\w+)\s*=\s*(?:this->)?(\w+)\s*\(", t):
            if m.group(2) in returns:
                found.append((path, m.start(1), m.group(1), returns[m.group(2)], "="))
    bodies = {p: function_bodies(t) for p, t in files.items()}
    out = []
    for path, offset, name, sizes, after in found:
        scope = _scope(files[path], offset, after, bodies[path])
        if scope is not False:
            out.append(ArrayDecl(path, offset, name, sizes, scope))
    return out


def _seen(decls: list[ArrayDecl], path: str, offset: int) -> ArrayDecl | None:
    """The declaration of DECLS (one name's) that a use at OFFSET of PATH sees: the innermost, the last before it."""
    local = [
        d
        for d in decls
        if d.path == path
        and d.scope
        and d.scope[0] < offset < d.scope[1]
        and d.offset < offset
    ]
    if local:
        return max(local, key=lambda d: d.offset)
    outside = [d for d in decls if d.scope is None]
    return next((d for d in outside if d.path == path), outside[0] if outside else None)


def spec_set(texts: typing.Iterable[str]) -> dict[str, str]:
    """name -> the expression it is assigned, for each name (or member) blanked C/C++ TEXTS assign from a spec field
    (SPEC_SEED) or from such a name, unclamped (CLAMPED)."""
    assigns: dict[str, list[str]] = collections.defaultdict(list)
    for t in texts:
        for m in ASSIGN.finditer(t):
            assigns[m.group(1)].append(" ".join(m.group(2).split()))
    out: dict[str, str] = {}
    grown = True
    while grown:
        grown = False
        for name, exprs in assigns.items():
            for e in exprs if name not in out else ():
                if not CLAMPED.search(e) and (
                    SPEC_SEED.search(e) or set(IDENT.findall(e)) & out.keys()
                ):
                    out[name], grown = e, True
                    break
    return out


def _bounded(names: list[str], derived: dict[str, str], text: str, limits) -> bool:
    """Whether TEXT compares one of NAMES, or a name or field one is made from (DERIVED), with a number of 2 or more,
    a size, one of the constants LIMITS or a *max*/*cap*/*limit* name (`!=` too: a check against a list of values).
    """
    seen: set[str] = set()
    todo = list(names)
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo += IDENT.findall(derived.get(x, ""))
    alt = "|".join(map(re.escape, sorted(seen)))
    limit = "|".join(
        [
            r"\b(?:[2-9]|1\d)\d*\b",
            r"\w+\.size\(\)",
            r"std::size",
            r"sizeof",
            r"\w*(?i:max|cap|limit)\w*",
        ]
        + [rf"\b{re.escape(c)}\b" for c in sorted(limits)]
    )
    return bool(
        re.search(rf"\b(?:{alt})\b\s*(?:<=?|>=?|[=!]=)\s*(?:{limit})", text)
        or re.search(rf"(?:{limit})\s*(?:<=?|>=?|[=!]=)\s*\b(?:{alt})\b", text)
    )


def _loop_body(text: str, i: int) -> tuple[int, str]:
    """The offset and text of the body of the for loop whose header's condition ends at TEXT[i]: its block, or its one
    statement (a nested loop's whole)."""
    depth = 1
    while i < len(text) and depth:
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    while i < len(text) and text[i].isspace():
        i += 1
    parens = braces = 0
    for k in range(i, len(text)):
        ch = text[k]
        parens += {"(": 1, ")": -1}.get(ch, 0)
        braces += {"{": 1, "}": -1}.get(ch, 0)
        if parens == 0 and braces == 0 and ch in "};":
            return i, text[i : k + 1]
    return i, text[i:]


def spec_loops(
    files: dict[str, str], added: dict[str, set[int]]
) -> list[tuple[str, int, str]]:
    """(path, line, what) for each fixed array of the unit FILES (path -> text) that a loop on an ADDED line of its
    path indexes up to a bound the spec sets with no comparison in the unit that bounds it (_bounded), once per path,
    array and bound."""
    blanked = {p: blank_cxx(t) for p, t in files.items()}
    by_name: dict[str, list[ArrayDecl]] = collections.defaultdict(list)
    for d in fixed_arrays(blanked):
        by_name[d.name].append(d)
    if not by_name:
        return []
    texts = list(blanked.values())
    derived, limits, whole = spec_set(texts), constants(texts), "\n".join(texts)
    out: dict[tuple, tuple[str, int, str]] = {}
    for path, lines in added.items():
        text = blanked.get(path) or ""
        at = Offsets(text)
        for m in FOR_LOOP.finditer(text):
            var, bound = m.group(1), " ".join(m.group(3).split())
            names = IDENT.findall(bound)
            source = next((x for x in reversed(names) if x in derived), "")
            if (
                var != m.group(2)
                or CLAMPED.search(bound)
                or not (source or SPEC_SEED.search(bound))
                or at.line(m.start()) not in lines
            ):
                continue
            start, body = _loop_body(text, m.end())
            for a in INDEXED.finditer(body):
                decl = _seen(by_name.get(a.group(1), []), path, start + a.start())
                index = [s.strip() for s in re.findall(r"\[([^\[\]]*)\]", a.group(2))]
                k = index.index(var) if var in index else -1
                key = (path, a.group(1), bound)
                if not decl or not 0 <= k < len(decl.sizes) or key in out:
                    continue
                if _bounded([source] if source else names, derived, whole, limits):
                    continue
                how = f" ({source} = {derived[source][:60]})" if source else ""
                out[key] = (
                    path,
                    at.line(m.start()),
                    f"`{a.group(1)}[{var}]` ({decl.sizes[k]} slots) in a loop to `{bound}`, which the spec sets{how}, "
                    f"with no check against {decl.sizes[k]}",
                )
    return sorted(out.values())


def loop_bounds(
    repo: str, head: str, diff: dict, K: str, texts: dict[str, str]
) -> list[dict]:
    """spec_loops on the PR's files TEXTS (path -> head text), a folder at a time with the headers they include from
    it."""
    folders: dict[str, list[str]] = collections.defaultdict(list)
    for p in texts:
        folders[posixpath.dirname(p)].append(p)
    headers = {
        d: {
            posixpath.normpath(in_dir(d, m.group(1)))
            for p in ps
            for m in QUOTED_INCLUDE.finditer(texts.get(p) or "")
        }
        - set(ps)
        for d, ps in folders.items()
    }
    header_texts = file_texts(repo, head, sorted(set().union(*headers.values())))
    out = []
    for d, ps in sorted(folders.items()):
        files = {p: texts[p] for p in ps if texts.get(p)}
        files.update({h: header_texts[h] for h in headers[d] if header_texts.get(h)})
        added = {p: {n for n, _ in diff[p]["lines"]} for p in ps}
        out += [item(p, K, n, what) for p, n, what in spec_loops(files, added)]
    return out


def arraywrites(repo: str, mb: str, head: str, diff: dict, K: str) -> list[dict]:
    """The fixed arrays the PR's changed C/C++ files under K outside tests index past their slots: write_sites, then
    loop_bounds."""
    cands = changed(
        diff,
        lambda p: p.startswith(K + "/")
        and bool(CXX.search(p))
        and not TEST.search(rel_path(p, K)),
    )
    if not cands:
        return []
    texts = file_texts(repo, head, cands)
    return write_sites(repo, mb, diff, K, texts) + loop_bounds(
        repo, head, diff, K, texts
    )


# A failure test NaN passes: `if err >= tol: fail` and `(err > tol).sum()` are false for NaN.
NAN_IF = re.compile(
    r"\bif\b[^#\n]*\b\w*(?:err|diff|delta|error|dev|mismatch)\w*(?:\.max\(\)|\))?\s*>=?\s*"
    r"\w*(?:tol|atol|rtol|eps|bound|limit|thresh)\w*"
)
NAN_COUNT = re.compile(
    r"\((?:[^()]*\b(?:err|diff|delta|error)\w*)\s*>=?\s*\w*(?:tol|atol|rtol|eps)\w*\s*\)\s*\."
    r"(?:sum|any|nonzero|count_nonzero)\("
)
NAN_SAFE = re.compile(
    r"isnan|isfinite|nan_to_num|allclose|assert_close|equal_nan|\bnan\b", re.I
)


# A test's output filled with zeros, handed to a kernel launch and read after it: an element the kernel never writes
# still matches a reference that is zero there (a NaN fill fails it). A buffer the kernel adds into starts at zero on
# purpose: a name that says so (ZERO_START), a comment above it that says so, or a fill of the buffer in the test,
# spares it.
ZEROS = re.compile(r"(?:^|\.)(?:zeros|zeros_like|new_zeros)$")
ZEROS_LINE = re.compile(r"\bzeros(?:_like)?\s*\(|\.new_zeros\s*\(")
# A call that writes into the outputs it gets (_handed): a launch or a kernel by its name, or any call made for its
# effect (a statement of its own) save one whose name says it checks, shows, keeps or copies what it gets, or a class
# (a capitalized name), which builds an object from what it gets.
LAUNCH = re.compile(r"(?i)launch|kernel")
NOT_WRITER = re.compile(
    r"(?i)^(?:assert|check|expect|verify|compare|print|pprint|log|debug|info|warn|error|append|extend|insert|add|"
    r"update|put|push|setdefault|remove|discard|save|dump|write|show|plot|imshow|display|register|record|copy|memcpy)"
)
ZERO_MEANT = re.compile(
    r"(?i)accumulat|\badds?\s+(?:in)?to\b|atomic|zeroed\s*:|on purpose|\breduc"
)
ZERO_COMMENT_LINES = 5
ZERO_START = frozenset(
    "acc accum accumulator count counts counter counters flag flags hist histogram lock locks partial partials "
    "scratch sem semaphore sum sums workspace ws".split()
)


def _dotted_name(node: ast.AST) -> str:
    """A name chain as written (`np.zeros`, `kernel.launch`); '' when NODE is not one."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id] + parts[::-1]) if isinstance(node, ast.Name) else ""


def _callee(call: ast.Call) -> str:
    """A call's callee as written (`kernel.launch`); a launch by subscript (`blur[grid](...)`) by its kernel."""
    func = call.func.value if isinstance(call.func, ast.Subscript) else call.func
    return _dotted_name(func)


def _handed(call: ast.Call, statement: bool) -> list[ast.Name]:
    """The names a call may write into: for a launch or a kernel (LAUNCH), every name in its arguments; for a call made
    for its effect (STATEMENT) whose name is neither a reader's (NOT_WRITER) nor a class's (capitalized), each
    argument that is a name, an element or a slice of one, or a name in a tuple or list (an out-argument); none for
    any other call.
    """
    name = _callee(call).rsplit(".", 1)[-1]
    args = list(call.args) + [kw.value for kw in call.keywords]
    if LAUNCH.search(name):
        return [x for a in args for x in ast.walk(a) if isinstance(x, ast.Name)]
    if (
        not statement
        or not name
        or name.lstrip("_")[:1].isupper()
        or NOT_WRITER.search(name)
    ):
        return []
    out = []
    for a in args:
        for x in a.elts if isinstance(a, (ast.Tuple, ast.List)) else [a]:
            while isinstance(x, (ast.Subscript, ast.Starred)):
                x = x.value
            if isinstance(x, ast.Name):
                out.append(x)
    return out


def zero_filled(src: str | None, added: set[int]) -> list[tuple[int, str, str]]:
    """(line, the zero fill, the call) for each output a function of a test fills with zeros on an ADDED line, hands
    to a call that writes into it (_handed) and reads after it (itself or through a buffer made from it), with no fill
    of its own in the function, no name that says it starts at zero (ZERO_START) and no comment in the
    ZERO_COMMENT_LINES above it that the kernel adds into it."""
    tree = parse_py(src)
    rows = (src or "").split("\n")
    out: dict[int, tuple[int, str, str]] = {}
    for fn in ast.walk(tree) if tree else ():
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(ast.walk(fn))
        assigns = [
            n
            for n in nodes
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and isinstance(n.value, ast.Call)
        ]
        # name -> the line of the zero fill it holds or was made from
        origin = {
            a.targets[0].id: a.lineno
            for a in assigns
            if ZEROS.search(_dotted_name(a.value.func))
            and a.lineno in added
            and not ZERO_START & set(a.targets[0].id.lower().split("_"))
        }
        grown = True
        while grown:
            grown = False
            for a in assigns:
                name = a.targets[0].id
                if name in origin:
                    continue
                inputs = list(a.value.args) + [kw.value for kw in a.value.keywords]
                if isinstance(a.value.func, ast.Attribute):
                    inputs.append(a.value.func.value)  # `out.cuda()`, `out.to(device)`
                got = next(
                    (
                        origin[x.id]
                        for x in inputs
                        if isinstance(x, ast.Name) and x.id in origin
                    ),
                    None,
                )
                if got is not None:
                    origin[name], grown = got, True
        filled = {
            n.func.value.id
            for n in nodes
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("fill", "fill_", "copy_")
            and isinstance(n.func.value, ast.Name)
        } | {
            t.value.id
            for n in nodes
            if isinstance(n, (ast.Assign, ast.AugAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
        }
        spared = {line for name, line in origin.items() if name in filled}
        reads = [
            (x.lineno, origin[x.id])
            for x in nodes
            if isinstance(x, ast.Name)
            and isinstance(x.ctx, ast.Load)
            and x.id in origin
        ]
        statements = {
            id(n.value)
            for n in nodes
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        }
        for call in nodes:
            if not isinstance(call, ast.Call):
                continue
            for x in _handed(call, id(call) in statements):
                line = origin.get(x.id)
                if line is None or line in spared or line in out:
                    continue
                end = call.end_lineno or call.lineno
                if not any(n > end and got == line for n, got in reads):
                    continue
                above = "\n".join(rows[max(0, line - 1 - ZERO_COMMENT_LINES) : line])
                if not ZERO_MEANT.search(above):
                    out[line] = (line, rows[line - 1].strip(), _callee(call))
    return [out[n] for n in sorted(out)]


def nanblind(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    cands = [
        (p, n, t)
        for p, rec in sorted(diff.items())
        if p.endswith(".py") and not is_doc(p)
        for n, t in rec["lines"]
        if not is_comment(p, t)
        and (NAN_IF.search(t) or NAN_COUNT.search(t))
        and not NAN_SAFE.search(t)
    ]
    zeroed = [
        p
        for p, rec in sorted(diff.items())
        if PY_TEST.search(p)
        and not is_doc(p)
        and any(ZEROS_LINE.search(t) for _, t in rec["lines"])
    ]
    if not cands and not zeroed:
        return []
    t = file_texts(repo, head, [p for p, _, _ in cands] + zeroed)
    out = []
    for path, num, text in cands:
        lines = (t.get(path) or "").split("\n")
        if NAN_SAFE.search("\n".join(lines[max(0, num - 7) : num + 3])):
            continue
        out.append(
            {
                "at": f"{rel_path(path, K)}:{num}",
                "what": f"`{text.strip()[:90]}`: a NaN error compares false, so "
                "it passes (no isnan/isfinite nearby)",
            }
        )
    for path in zeroed:
        added = {n for n, _ in diff[path]["lines"]}
        for num, text, callee in zero_filled(t.get(path), added):
            out.append(
                {
                    "at": f"{rel_path(path, K)}:{num}",
                    "what": f"`{text[:90]}`: a zero-filled output goes to {callee}(), so an element the kernel "
                    "never writes matches a zero reference (fill it with NaN)",
                }
            )
    return out


# A test module that imports an optional package (the key optional_modules) at module level with no importorskip: the
# shared CTest lanes do not all install it, so collection fails there (ml_dtypes, for example).
def optimports(repo: str, head: str, diff: dict, K: str, modules) -> list[dict]:
    """The unguarded module-level imports of MODULES (the key's top-level package names) in DIFF's test modules."""
    modules = tuple(str(m) for m in modules or () if m)
    if not modules:
        return []
    alt = "|".join(map(re.escape, modules))
    files = [
        p
        for p, rec in sorted(diff.items())
        if p.endswith(".py")
        and PY_TEST.search(p)
        and any(
            re.match(rf"\s*(?:import|from)\s+(?:{alt})\b", t) for _, t in rec["lines"]
        )
    ]
    if not files:
        return []
    t = file_texts(repo, head, files)
    out = []
    for path in files:
        src = t.get(path) or ""
        tree = parse_py(src)
        added = {n for n, _ in diff[path]["lines"]}
        for node in tree.body if tree else []:
            if (
                not isinstance(node, (ast.Import, ast.ImportFrom))
                or node.lineno not in added
            ):
                continue
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for mod in mods:
                root = mod.split(".")[0]
                if root in modules and not re.search(
                    rf"importorskip\(\s*[\"']{root}\b", src
                ):
                    out.append(
                        {
                            "at": f"{rel_path(path, K)}:{node.lineno}",
                            "what": f"`import {mod}` at module level with "
                            "no pytest.importorskip: collection fails where it is not installed",
                        }
                    )
    return out


# A Markdown file whose numbered headings repeat a number at one level, the PR adding one of them.
MD_HEADING = re.compile(r"^(#{1,6})\s+§?(\d+(?:\.\d+)*)[.)]?\s")


def md_numbers(src: str | None) -> dict[tuple[str, str], list[int]]:
    """(level, number) -> the lines of the numbered headings, outside fenced code."""
    out: dict[tuple[str, str], list[int]] = {}
    fence = None
    for i, ln in enumerate((src or "").split("\n"), 1):
        f = re.match(r"^\s*(`{3,}|~{3,})", ln)
        if f:
            fence = (
                None if fence and f.group(1)[0] == fence else (fence or f.group(1)[0])
            )
            continue
        m = None if fence else MD_HEADING.match(ln)
        if m:
            out.setdefault((m.group(1), m.group(2)), []).append(i)
    return out


def mdheadings(repo: str, mb: str, head: str, diff: dict, K: str) -> list[dict]:
    files = [
        p
        for p, rec in sorted(diff.items())
        if p.endswith(".md") and any(MD_HEADING.match(t) for _, t in rec["lines"])
    ]
    if not files:
        return []
    now = file_texts(repo, head, files)
    olds = {p: old_path(p, diff[p]) for p in files}
    was = file_texts(repo, mb, [o for o in olds.values() if o])
    out = []
    for path in files:
        added = {n for n, _ in diff[path]["lines"]}
        before = md_numbers(was.get(olds[path])) if olds[path] else {}
        for (lvl, num), at in sorted(
            md_numbers(now.get(path)).items(), key=lambda kv: kv[1][0]
        ):
            if (
                len(at) > 1
                and added & set(at)
                and len(at) > len(before.get((lvl, num), []))
            ):
                out.append(
                    {
                        "at": f"{rel_path(path, K)}:{at[-1]}",
                        "what": f"heading `{lvl} {num}` appears {len(at)} times "
                        f"(lines {', '.join(map(str, at))})",
                    }
                )
    return out


# Lead: files of one kind changed with no file of the kind the repository pairs them with in the PR (the home
# repository's peer-review rules §A.9: a shared lowerer and an `<op>_emit.{py,c}` parity pair). Peers asked for one on
# a few of the PRs this fires on: whether the change needs a pair is the verifier's call. A rule of the key
# paired_changes: {"changed": a regular expression matched at the start of a path under the watched folder,
# "changed_name": what those files are, "pair": a regular expression searched in every path of the PR,
# "pair_name": what the pair is}.
def paritypair(diff: dict, K: str, pairs) -> list[dict]:
    """A lead per rule of PAIRS (the key's) whose files DIFF changes with none of its pair."""
    out = []
    for rule in pairs or ():
        changed, pair = str(rule.get("changed") or ""), str(rule.get("pair") or "")
        if not changed or not pair:
            raise ValueError(f"a paired_changes rule needs changed and pair: {rule!r}")
        low = [
            rel_path(p, K)
            for p in sorted(diff)
            if p.startswith(K + "/") and re.match(changed, rel_path(p, K))
        ]
        if not low or any(re.search(pair, p) for p in diff):
            continue
        out.append(
            {
                "at": low[0],
                "what": f"{len(low)} {rule.get('changed_name') or 'paired'} file{'s' * (len(low) != 1)} changed ("
                + ", ".join(p.rsplit("/", 1)[-1] for p in low[:4])
                + (f" +{len(low) - 4}" if len(low) > 4 else "")
                + f") and no {rule.get('pair_name') or 'pair'} in the PR",
            }
        )
    return out


# Lead: a tuple-unpack target in new code that its function never reads (the peer-review rules §E.6).
def unpack(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    files = [
        p
        for p, rec in sorted(diff.items())
        if rec["lines"]
        and p.endswith(".py")
        and p.startswith(K + "/")
        and not TEST.search(rel_path(p, K))
    ]
    t = file_texts(repo, head, files)
    out, seen = [], set()
    for path in files:
        tree = parse_py(t.get(path))
        added = {n for n, _ in diff[path]["lines"]}
        for f in ast.walk(tree) if tree else ():
            if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            loads = {
                n.id
                for n in ast.walk(f)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            for n in ast.walk(f):
                if (
                    isinstance(n, ast.Assign)
                    and n.lineno in added
                    and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Tuple)
                    and (path, n.lineno) not in seen
                ):
                    dead = [
                        e.id
                        for e in n.targets[0].elts
                        if isinstance(e, ast.Name)
                        and not e.id.startswith("_")
                        and e.id not in loads
                    ]
                    if dead:
                        seen.add((path, n.lineno))
                        out.append(
                            {
                                "at": f"{rel_path(path, K)}:{n.lineno}",
                                "what": f"{', '.join(dead)} never read "
                                f"in {f.name}()",
                            }
                        )
    return out


# check -> (function of the run's context, one item, many items, the pass line)
LINE_CHECKS = {
    "splittaut": (
        lambda c: splittaut(c.diff, c.K),
        "split tautology",
        "split tautologies",
        "no literal tested against split() pieces it cannot be",
    ),
    "sibimports": (
        lambda c: sibimports(c.repo, c.head, c.diff, c.K),
        "bare sibling test import",
        "bare sibling test imports",
        "no bare sibling test import without a sys.path insert",
    ),
    "workload": (
        lambda c: workload(c.diff, c.K),
        "kernel name with workload sizes",
        "kernel names with workload sizes",
        "no workload sizes (such as M256N128K64) in added kernel names",
    ),
    "prnumbers": (
        lambda c: prnumbers(c.diff, c.K, c.slug),
        "pull-request reference",
        "pull-request references",
        "no pull-request reference in the added lines",
    ),
    "perfnotes": (
        lambda c: perfnotes(c.repo, c.head, c.diff, c.K),
        "timing or speedup in a source comment",
        "timings or speedups in source comments",
        "no measured timing or speedup in source comments the PR adds or edits",
    ),
    "backedges": (
        lambda c: backedges(c.repo, c.mb, c.head, c.diff, c.K, c.v["layers"]),
        "new back-edge into a layer",
        "new back-edges into a layer",
        "no file newly reaches into a layer it must not use",
    ),
    "abiversion": (
        lambda c: abiversion(c.repo, c.mb, c.head, c.diff, c.K, c.v["abi"]),
        "kernarg change with the ABI string kept",
        "kernarg changes with the ABI string kept",
        "no kernarg or signature change with its ABI string kept",
    ),
    "arraywrites": (
        lambda c: arraywrites(c.repo, c.mb, c.head, c.diff, c.K),
        "fixed array indexed past its slots",
        "fixed arrays indexed past their slots",
        "no fixed array gains write sites beyond its slots, and no added loop indexes one up to a bound the spec sets "
        "without a check",
    ),
    "nanblind": (
        lambda c: nanblind(c.repo, c.head, c.diff, c.K),
        "numeric test a wrong output passes",
        "numeric tests a wrong output passes",
        "no NaN-blind error comparison and no zero-filled output handed to a launch in added lines",
    ),
    "optimports": (
        lambda c: optimports(c.repo, c.head, c.diff, c.K, c.v["optional_modules"]),
        "unguarded optional test import",
        "unguarded optional test imports",
        "no optional package imported unguarded at test module level",
    ),
    "mdheadings": (
        lambda c: mdheadings(c.repo, c.mb, c.head, c.diff, c.K),
        "duplicate numbered heading",
        "duplicate numbered headings",
        "no numbered Markdown heading repeated",
    ),
    "paritypair": (
        lambda c: paritypair(c.diff, c.K, c.v["paired_changes"]),
        "change with no file of its pair",
        "changes with no file of their pair",
        "no change without a file of the kind it pairs with",
    ),
    "unpack": (
        lambda c: unpack(c.repo, c.head, c.diff, c.K),
        "unused unpack target",
        "unused unpack targets",
        "no unused tuple-unpack target in added lines",
    ),
    "perfverdicts": (
        lambda c: perfverdicts(c.repo, c.head, c.diff, c.K),
        "measured verdict in words in a source comment",
        "measured verdicts in words in source comments",
        "no measured verdict in words in source comments the PR adds or edits",
    ),
    "perfrecords": (
        lambda c: perfrecords(c.repo, c.mb, c.head, c.diff, c.K),
        "deleted record of a measured result",
        "deleted records of a measured result",
        "no deleted comment recorded a measured result beside changed code",
    ),
}


# --- running and reporting --------------------------------------------------------------------------------------------


def run(check: str, a) -> dict:
    """{"items": [...], "error": str|None, "secs", plus what the report says}. A: the tool's arguments (repo, head,
    base, rocke_path; title or meta; slug, pr or threads_json; allow; values, the check's values by their names in the
    section, the package's for those it leaves out)."""
    t0 = time.monotonic()
    res: dict = {"check": check, "items": [], "error": None}
    given = getattr(a, "values", None) or {}
    v = {k: given[k] if k in given else d for k, d in values({}, check).items()}
    res["unset"] = unset(check, v)
    try:
        if res["unset"]:
            pass
        elif check == "title":
            res["title"] = (
                a.title
                if a.title is not None
                else meta_title(a.meta) if a.meta else None
            )
            if res["title"] is None:
                raise prtree.NotRun("no title given (--meta or --title)")
            why = title_problem(res["title"])
            res["items"] = [{"why": why}] if why else []
        elif check == "threads":
            data = thread_data(a)
            res["items"] = unanswered(data, a.rocke_path)
            res["live"] = sum(
                1
                for t in data.get("threads") or []
                if not t.get("isResolved") and not t.get("isOutdated")
            )
        else:
            mb = prtree.merge_base(a.repo, a.base, a.head)
            diff = pr_diff(a.repo, mb, a.head, removed=check in LINE_CHECKS)
            res["files"] = len(diff)
            K = a.rocke_path
            if check in LINE_CHECKS:
                res["items"] = LINE_CHECKS[check][0](
                    types.SimpleNamespace(
                        repo=a.repo,
                        head=a.head,
                        base=a.base,
                        merged=getattr(a, "merged", None),
                        meta_file=getattr(a, "meta", None),
                        mb=mb,
                        K=K,
                        diff=diff,
                        v=v,
                        slug=getattr(a, "slug", None) or "",
                        pr=getattr(a, "pr", None),
                        job_logs=getattr(a, "job_logs", None),
                        meta=functools.partial(staged_meta, getattr(a, "meta", None)),
                        threads=functools.partial(thread_data, a),
                    )
                )
            elif check == "trackers":
                res["items"] = trackers(diff, K, a.allow)
            elif check == "envdocs":
                res["prefix"], res["doc"] = v["env_prefix"], v["env_doc"]
                res["items"] = envdocs(
                    a.repo, a.head, mb, K, diff, v["env_prefix"], v["env_doc"]
                )
                res["reads"] = len(env_reads(diff, K, v["env_prefix"]))
            elif check == "testlists":
                folders = v["listed_test_folders"]
                res["new_tests"] = len(new_listed_tests(diff, K, folders))
                res["items"] = testlists(a.repo, a.head, K, diff, folders)
            elif check == "cppenv":
                res["items"] = cppenv(diff, K)
            elif check == "peerleads":
                res["items"] = peerleads(diff, K, v["library_code"])
    except (
        prtree.NotRun,
        gitops.GitError,
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        res["error"] = str(exc)[:300]
    res["secs"] = round(time.monotonic() - t0, 1)
    return res


def verdict(res: dict) -> tuple[str, str]:
    c, items = res["check"], res["items"]
    if res.get("error"):
        return "skip", f"NOT RUN: {res['error'][:180]}"
    if res.get("unset"):
        return (
            "pass",
            f"nothing to check: this repository sets no {', '.join(res['unset'])}",
        )
    if c in LINE_CHECKS:
        _fn, one, many, clean = LINE_CHECKS[c]
        flags = [x for x in items if not x.get("lead")]
        more = leads_note(len(items) - len(flags))
        if not flags:
            return "pass", clean + more
        n = len(flags)
        return "fail", f"{n} {one if n == 1 else many}{more}: " + ", ".join(
            x["at"] for x in flags[:3]
        ) + (f" +{n - 3}" if n > 3 else "")
    if not items:
        return (
            "pass",
            {
                "threads": f"no live thread waits for an owner's reply ({res.get('live', 0)} live)",
                "trackers": "no tracker ID in the added lines",
                "envdocs": f"{str(res.get('doc')).rsplit('/', 1)[-1]} names every {res.get('prefix')}* variable "
                f"the code newly reads ({res.get('reads', 0)} read)",
                "testlists": (
                    f"every new test is in a CMake or CTest list ({res.get('new_tests', 0)} new)"
                    if res.get("new_tests")
                    else "no new test file in a listed test folder"
                ),
                "cppenv": "no getenv in added C/C++ lines",
                "title": "a Conventional Commits title",
                "peerleads": "no lead",
            }[c],
        )
    n = len(items)
    if c == "threads":
        by: dict[str, int] = {}
        for t in items:
            by[t["reviewer"]] = by.get(t["reviewer"], 0) + 1
        return (
            "fail",
            f"{n} live thread{'s' * (n != 1)} with no owner reply: "
            + ", ".join(
                f"{k} {v}"
                for k, v in sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        )
    if c == "trackers":
        ids = list(dict.fromkeys(x["id"] for x in items))
        return (
            "fail",
            f"{n} tracker ID{'s' * (n != 1)} in added lines: {', '.join(ids[:4])}"
            + (f" +{len(ids) - 4}" if len(ids) > 4 else ""),
        )
    if c == "envdocs":
        return (
            "fail",
            f"{n} {res.get('prefix')}* variable{'s' * (n != 1)} read and not in {res.get('doc')}: "
            + ", ".join(x["name"] for x in items[:4])
            + (f" +{n - 4}" if n > 4 else ""),
        )
    if c == "testlists":
        return (
            "fail",
            f"{n} new test{'s' * (n != 1)} in no CMake or CTest list (no CI lane runs "
            f"{'them' if n != 1 else 'it'}): "
            + ", ".join(x["test"].rsplit("/", 1)[-1] for x in items[:3])
            + (f" +{n - 3}" if n > 3 else ""),
        )
    if c == "cppenv":
        return (
            "fail",
            f"{n} getenv call{'s' * (n != 1)} in added C/C++ lines: "
            + ", ".join(x["at"] for x in items[:3])
            + (f" +{n - 3}" if n > 3 else ""),
        )
    if c == "title":
        return "fail", f"not a Conventional Commits title: {items[0]['why']}"
    kinds: dict[str, int] = {}
    for x in items:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    return "fail", f"{n} lead{'s' * (n != 1)}: " + ", ".join(
        f"{k} {v}" for k, v in kinds.items()
    )


def render(res: dict) -> list[str]:
    c = res["check"]
    tag, _key, _title, lead = CHECKS[c]
    word = "LEAD" if lead else "FLAG"
    out = []
    if res.get("error"):
        out.append(f"NOT RUN: {res['error']}")
    elif c == "title":
        out.append(f"title: {res['title']}")
        out += [
            f"{word} {x['why']} (a Conventional Commits PR title: `type(scope): subject`)"
            for x in res["items"]
        ]
    else:
        shown = sorted(res["items"], key=lambda x: bool(x.get("lead")))

        def word_of(x: dict) -> str:
            return "LEAD" if lead or x.get("lead") else "FLAG"

        for x in shown[:SHOWN]:
            if c == "threads":
                out.append(
                    f"{word_of(x)} {x['reviewer']} at {x['where']} ({x['at']}Z, {x['replies']} other repl"
                    f"{'ies' if x['replies'] != 1 else 'y'}): {x['url']}"
                )
            elif c == "trackers":
                out.append(f"{word_of(x)} {x['at']}: {x['id']}")
            elif c == "envdocs":
                out.append(
                    f"{word_of(x)} {x['at']}: reads {x['name']}, which {res.get('doc')} does not name"
                )
            elif c == "testlists":
                out.append(
                    f"{word_of(x)} {x['test']}: no CMakeLists.txt, .cmake or YAML file names it or a directory "
                    "above it"
                )
            elif c == "cppenv":
                out.append(f"{word_of(x)} {x['at']}: getenv({x['what']})")
            elif c in LINE_CHECKS:
                out.append(
                    f"{word_of(x)} {x['at']}: {x['what']}"
                    + (f" {x['more']}" if x.get("more") else "")
                )
            else:
                out.append(f"{word_of(x)} {x['kind']}: {x['at']}: {x['text']}")
        for w in ("FLAG", "LEAD"):
            rest = sum(1 for x in shown[SHOWN:] if word_of(x) == w)
            if rest:
                out.append(f"{w} +{rest} more")
    out.append(" ".join((tag,) + verdict(res)))
    return out


# --- the check families -----------------------------------------------------------------------------------------------


def register(family) -> None:
    """Add a family module's checks (its CHECKS, KEYS, VALUES_ONLY, LINE_CHECKS and NEEDS; its SECTION, TIME_LIMIT_S
    and NICE when it states them) to this module's tables."""
    global VALUES_ONLY
    CHECKS.update(family.CHECKS)
    KEYS.update(family.KEYS)
    VALUES_ONLY += tuple(family.VALUES_ONLY)
    LINE_CHECKS.update(family.LINE_CHECKS)
    NEEDS.update(getattr(family, "NEEDS", {}))
    for check in family.CHECKS:
        if getattr(family, "SECTION", SECTION) != SECTION:
            SECTIONS[check] = family.SECTION
        if getattr(family, "TIME_LIMIT_S", None):
            TIME_LIMIT_S[check] = family.TIME_LIMIT_S
        if getattr(family, "NICE", False):
            NICE.add(check)


register(lint_checks)
register(coverage_checks)
register(pr_checks)
register(ci_checks)
register(tree_checks)
