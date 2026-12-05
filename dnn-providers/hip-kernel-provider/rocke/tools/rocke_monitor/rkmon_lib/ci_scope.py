# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the CI at a PR's head covers of what the PR changes: the checks' CI scope section (tools/ci_scope.py), the
post gate's CI premise (premises.ci_premise) and the tick's read of CI that finished after our post
(rkmon_lib/ci_watch.py).

The watched folder's test jobs are the CI jobs whose names match config `develop_rocke_job_pattern` (searched without
regard to case; blank: every job). A job ran when its latest attempt (ci_runs.latest) completed with success or a
failure (ci_runs.failed); a skipped, cancelled or neutral one did not. The PR's project is the watched folder's parent
folder (the folder itself when it has none); the rules apply to a PR that changes a file there.

The coverage rules (`coverage`) are decided once the CI jobs they read at the head have finished (`waits_for`: no
watched job and no job that names an arch still runs, as a test job appears only once the build it tests has finished;
while no watched job exists yet, no check run at all); until then there is no item. They look at the test jobs
on a GPU, those whose names name an arch, when any CI job at the head names one (all the test jobs when none does),
each rule an item {"rule", "key", "what"}:
- NO_TESTS: none of them ran at the head (none exists, or each was skipped or cancelled); or the PR changes a CI
  workflow file (under .github/) and the logs of those that ran (LOGS_READ at most, read until one does; the jobs named
  after the watched folder or its project first, `log_order`) run none of the CTest entries the watched folder
  registers.
- BASE: the test jobs ran none of those entries and the PR changes no CI workflow file: the PR lands where no CI runs
  its tests. When a test job named after the watched folder or its project ran, its base branch's CI (or the build's
  settings) leaves them out; when only other projects' test jobs ran, the folder's own did not run (a re-run may start
  them), and the item says so.
- ARCH, one per arch, a lead: a GPU arch the PR reaches that no test job that ran names, while a CI job at the head
  names it (an arch CI runs: a label or a re-run starts it). The PR reaches an arch when a file it changes in its
  project names the arch in its path, or a file there that includes or imports a changed file whose path names none (a
  shared file) names it in its path (`reach`, one level of includers, in the tree the checks build). Most changes to
  shared code reach an arch whose GPU tests CI runs only on a label, so an ARCH item is a lead for the reviewers,
  never a gate.
Arch tokens (`arch_tokens`) are `gfx` names in paths and job names, in any case and as a CamelCase part (`gfx942`,
`TestGfx950Conv`); a token ending in X (`gfx94X`) is a family: it covers every arch it starts (`covers`).

While an item of a GATING rule stands, the post gate refuses a 🟢 header light and a 🟢 Bots / CI row; while a watched
job (a build or a test) fails at the head and known_infra.explain finds no known infrastructure in it (a known
signature, the base failing the same, or other open PRs failing the same today), it refuses a header light above 🔴
unless the verifier's notes keep the light with a reason (`ci: <job> WHY`). The tick applies both to a review posted
before the CI at its head finished, once it has, and reads the jobs the light was kept over again (ci_watch). Not yet
run (`pending`): the test jobs, and the required checks, whose latest attempt has not completed.

A log's CTest entries are those shard_times.entry_times reads in it: each entry a result line (`k/m Test #N: NAME ...
sec`) finishes, and each a `Start N: NAME` line starts; LogNames keeps each job's in a cache folder (a completed job's
log does not change), a file per job, CACHE_DAYS at most. GETs only.
"""

from __future__ import annotations

import json
import pathlib
import re
import time
from typing import Callable

from . import ci_runs, gh, gitops, known_infra, paths, registry, shard_times
from .pr_lines import CXX, CXX_EXT, CXX_INCLUDE

LOGS_READ = 3  # test jobs' logs read at most, per head, until one runs an entry of the watched folder
CACHE_DAYS = 14
FACTS = "ci_scope.json"  # the checks' facts (tools/ci_scope.py --json), in the review's checks folder
SHARED_MAX = 80  # shared changed files whose includers are looked for
VIA_SHOWN = 3  # the files shown for one arch
# gfx, then a family (2 or 3 digits and X) or an arch (2 to 4 digits, a lower-case letter at most); at a word's start,
# or as a CamelCase part (Gfx after a lower-case letter or digit)
ARCH = re.compile(
    r"(?:(?<![A-Za-z0-9])[Gg]|(?<=[a-z0-9])G)[Ff][Xx](\d{2,3}[Xx]|\d{2,4}[a-f]?)(?![a-z0-9])"
)
CI_FILE = re.compile(r"^\.github/")
CODE_EXT = (*CXX_EXT, "py")
PY_IMPORT = re.compile(r"^\s*(?:from\s+\S+\s+import\b|import\s+\S)")
RULES = ("NO_TESTS", "BASE", "ARCH")
GATING = (
    "NO_TESTS",
    "BASE",
)  # the rules whose items keep a review's lights below green (ARCH is a lead)


def test_pattern(cfg: dict) -> re.Pattern:
    """The watched folder's test jobs: config develop_rocke_job_pattern, without regard to case (blank: every job)."""
    return re.compile(registry.value(cfg, "develop_rocke_job_pattern") or "", re.I)


def facts_path(cfg: dict, n: int) -> pathlib.Path:
    """Where PR n's review checks keep their facts (FACTS)."""
    return pathlib.Path(paths.get(cfg, "workers"), f"pr{n}", "checks", FACTS)


def read_facts(cfg: dict, n: int, head: str) -> dict | None:
    """The checks' facts for PR n when they are for HEAD; None otherwise (none, unreadable, or another head's)."""
    try:
        d = json.loads(facts_path(cfg, n).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("head") == head else None


def cache_dir(cfg: dict) -> str:
    """The folder LogNames keeps the job logs' CTest entries in: the monitor's cache's ci_scope."""
    return str(pathlib.Path(paths.get(cfg, "cache"), "ci_scope"))


def ran(run: dict) -> bool:
    """The attempt completed with success or a failure: its job ran."""
    return run["status"] == "completed" and (
        run["conclusion"] == "success" or ci_runs.failed(run)
    )


def test_runs(last: dict[str, dict], pat: re.Pattern) -> dict[str, dict]:
    """The test jobs among the latest attempts LAST (ci_runs.latest), by name."""
    return {k: r for k, r in last.items() if pat.search(k)}


def pending(
    last: dict[str, dict], pat: re.Pattern, required: list[str] = ()
) -> list[str]:
    """The test jobs and the REQUIRED checks whose latest attempt has not completed, by name."""
    return sorted(
        k
        for k, r in last.items()
        if ci_runs.running(r) and (pat.search(k) or k in required)
    )


# --- arches -----------------------------------------------------------------------------------------------------------


def arch_tokens(text: str) -> set[str]:
    """The arch tokens TEXT names, lower case (`gfx94x` for a family)."""
    return {"gfx" + m.group(1).lower() for m in ARCH.finditer(text)}


def covers(ci: str, arch: str) -> bool:
    """Whether a job that names token CI runs on ARCH: the same arch; CI a family (`gfx94x`) that ARCH starts with;
    or ARCH a family, or a short token (`gfx11`), that CI starts with."""
    c, a = ci.rstrip("x"), arch.rstrip("x")
    if c == a:
        return True
    if ci.endswith("x") and a.startswith(c):
        return True
    return (arch.endswith("x") or len(a) < 6) and c.startswith(a)


def project(K: str) -> str:
    """The watched folder's project: its parent folder, or the folder itself at the top."""
    return K.rsplit("/", 1)[0] if "/" in K.strip("/") else K


def squash(text: str) -> str:
    """TEXT in lower case with only its letters and digits: how a job's name and a folder's name are compared."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def own_names(K: str) -> tuple[str, ...]:
    """The names (squash) of the watched folder K and of its project: a job whose name holds one is theirs."""
    return tuple(
        dict.fromkeys(
            squash(p.rstrip("/").rsplit("/", 1)[-1])
            for p in (K, project(K))
            if p.strip("/")
        )
    )


def module_name(path: str) -> str:
    """The name a Python file is imported by: its stem, or its package's name for an `__init__.py`."""
    parts = path[: -len(".py")].split("/")
    return parts[-2] if parts[-1] == "__init__" and len(parts) > 1 else parts[-1]


def code_specs(scope: str) -> list[str]:
    """Pathspecs for the C, C++ and Python files under SCOPE."""
    return [f":(glob){scope.rstrip('/')}/**/*.{x}" for x in CODE_EXT]


def includers(
    repo: str, scope: str, shared: list[str], rev: str | None = None
) -> dict[str, list[str]]:
    """{shared file: the files under SCOPE that include it (C and C++: an #include whose path is the file's path's
    end) or import it (Python: an import line that names its module, module_name)}, from one `git grep` of REPO's
    working tree, or of its tree at REV (whose code files' blobs the clone must have: prtree.prefetch), through
    gitops.grep_lines.
    """
    cxx: dict[str, list[str]] = {}
    py: dict[str, list[str]] = {}
    for p in shared[:SHARED_MAX]:
        if p.endswith(".py"):
            py.setdefault(module_name(p), []).append(p)
        else:
            cxx.setdefault(p.rsplit("/", 1)[-1], []).append(p)
    if not cxx and not py:
        return {}
    hits = gitops.grep_lines(
        repo, rev, [*cxx, *py], code_specs(scope), timeout=240, lazy=rev is None
    )
    words = {k: re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in py}
    found: dict[str, set[str]] = {}
    for path, text in (
        (path, text) for path, lines in hits.items() for text in lines.values()
    ):
        if CXX.search(path):
            m = CXX_INCLUDE.match(text)
            inc = m.group(1) if m else ""
            for p in cxx.get(inc.rsplit("/", 1)[-1], []) if inc else []:
                if p != path and (p == inc or p.endswith("/" + inc)):
                    found.setdefault(p, set()).add(path)
        elif path.endswith(".py") and PY_IMPORT.match(text):
            for k, ps in py.items():
                if words[k].search(text):
                    found.update(
                        {p: found.get(p, set()) | {path} for p in ps if p != path}
                    )
    return {p: sorted(v) for p, v in found.items()}


def reach(
    changed: list[str], scope: str, incl: dict[str, list[str]]
) -> dict[str, list[list[str]]]:
    """{arch: [[changed file, the file that names the arch], ...]}: each arch a changed file under SCOPE names in its
    path, or that the path of one of a shared changed file's includers (INCL, `includers`) names.
    """
    out: dict[str, list[list[str]]] = {}
    for p in changed:
        if not (p == scope or p.startswith(scope.rstrip("/") + "/")):
            continue
        own = arch_tokens(p)
        for a in own:
            out.setdefault(a, []).append([p, p])
        if own:
            continue
        for via in incl.get(p, []):
            for a in arch_tokens(via):
                out.setdefault(a, []).append([p, via])
    return {a: v for a, v in sorted(out.items())}


def shared_files(changed: list[str], scope: str) -> list[str]:
    """The changed C, C++ and Python files under SCOPE whose paths name no arch."""
    return [
        p
        for p in changed
        if p.startswith(scope.rstrip("/") + "/")
        and (CXX.search(p) or p.endswith(".py"))
        and not arch_tokens(p)
    ]


# --- logs -------------------------------------------------------------------------------------------------------------


def ctest_names(text: str) -> list[str]:
    """The CTest entries a job's log runs (shard_times.entry_times): each one it finishes and each it starts and never
    finishes, once each."""
    done, unfinished = shard_times.entry_times(text)
    return sorted(set(done) | set(unfinished))


def registered_names(entries) -> set[str]:
    """The names of ENTRIES (cmake_tests.Entry) that a log can show: those without a variable reference."""
    return {e.name for e in entries if "$" not in e.name and "{" not in e.name}


class LogNames:
    """The CTest entries each job's log runs (ctest_names), read once per job: kept in the cache folder CACHE (a
    file per job) when it is given. A log that is not read gives None (`failed` counts it).
    """

    def __init__(self, cfg: dict, cache: str | None = None):
        self.cfg, self.cache, self.failed, self.read = cfg, cache, 0, 0
        self._got: dict[int, list[str] | None] = {}
        if cache:
            pathlib.Path(cache).mkdir(parents=True, exist_ok=True)
            cut = time.time() - CACHE_DAYS * 86400
            for f in pathlib.Path(cache).glob("*.json"):
                try:
                    if f.stat().st_mtime < cut:
                        f.unlink()
                except OSError:
                    pass

    def __call__(self, run: dict) -> list[str] | None:
        job = known_infra.job_id(run)
        if job is None:
            return None
        if job in self._got:
            return self._got[job]
        f = pathlib.Path(self.cache, f"{job}.json") if self.cache else None
        if f is not None and f.is_file():
            try:
                self._got[job] = json.loads(f.read_text(encoding="utf-8"))["ran"]
                return self._got[job]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        try:
            names = ctest_names(
                gh.raw(f"repos/{self.cfg['repo']}/actions/jobs/{job}/logs")
            )
        except gh.GhError:
            self.failed += 1
            self._got[job] = None
            return None
        self.read += 1
        self._got[job] = names
        if f is not None:
            try:
                f.write_text(json.dumps({"ran": names}), encoding="utf-8")
            except OSError:
                pass
        return names


# --- the rules --------------------------------------------------------------------------------------------------------


def log_order(tests: dict[str, dict], prefer: tuple[str, ...] = ()) -> list[str]:
    """The test jobs that ran, in the order their logs are read: those whose names hold one of PREFER (own_names)
    first, then those with the word "test", then by name."""
    done = [k for k, r in tests.items() if ran(r)]
    return sorted(
        done,
        key=lambda k: (
            not any(p in squash(k) for p in prefer),
            not re.search(r"\btest", k, re.I),
            k,
        ),
    )


def tests_ran(
    tests: dict[str, dict],
    registered: set[str],
    names: Callable[[dict], list[str] | None],
    most: int = LOGS_READ,
    prefer: tuple[str, ...] = (),
) -> tuple[str, str, list[str]]:
    """Whether the test jobs that ran ran an entry the watched folder registers: ("yes", the job, its first entries),
    ("no", the jobs read, []) when the logs read (MOST at most, in log_order) run none, or ("unknown", why, []) when
    no log was read, no test job ran or the folder registers none."""
    order = log_order(tests, prefer)
    if not registered:
        return "unknown", "the watched folder registers no CTest entry", []
    if not order:
        return "unknown", "no test job ran", []
    read = []
    for k in order[:most]:
        got = names(tests[k])
        if got is None:
            continue
        hit = sorted(set(got) & registered)
        if hit:
            return "yes", k, hit[:3]
        read.append(k)
    if not read:
        return "unknown", "no test job's log was read", []
    return "no", "; ".join(read), []


def waits_for(last: dict[str, dict], pat: re.Pattern) -> list[str]:
    """The check runs among LAST not completed that the coverage rules wait for: the watched jobs (PAT) and the jobs
    whose names name an arch (a GPU build or test, which a test job may follow); every one while no watched job exists
    yet. A job of neither kind (a lint, a docs build) does not hold them."""
    running = sorted(k for k, r in last.items() if ci_runs.running(r))
    if not test_runs(last, pat):
        return running
    return [k for k in running if pat.search(k) or arch_tokens(k)]


def coverage(
    last: dict[str, dict],
    pat: re.Pattern,
    *,
    registered: set[str],
    names: Callable[[dict], list[str] | None],
    ci_change: bool,
    reached: dict[str, list[list[str]]],
    prefer: tuple[str, ...] = (),
) -> tuple[list[dict], dict]:
    """The coverage items at a head whose latest attempts are LAST, and the facts they rest on: {"running": the check
    runs the rules wait for (`waits_for`), "ran": the test jobs that ran, "entries": tests_ran's answer, "arches": the
    tokens the test jobs that ran name, "known": the tokens any job names}. No item while one of those still runs. The
    test jobs are those on a GPU (whose names name an arch) when any job at the head names one, else all; PREFER
    (own_names) orders the logs read."""
    running = waits_for(last, pat)
    known = sorted({a for k in last for a in arch_tokens(k)})
    every = test_runs(last, pat)
    if known:
        tests, kind = {k: r for k, r in every.items() if arch_tokens(k)}, "GPU test job"
    else:
        tests, kind = every, "test job"
    done = {k: r for k, r in tests.items() if ran(r)}
    on = sorted({a for k in done for a in arch_tokens(k)})
    facts: dict = {
        "running": running,
        "ran": sorted(done),
        "entries": ["unknown", "", []],
        "arches": on,
        "known": known,
    }
    if running:
        facts["entries"][
            1
        ] = f"the CI jobs the coverage rules read still run ({len(running)})"
        return [], facts
    items: list[dict] = []
    if not done:
        what = (
            f"no {kind} of the watched folder ran at the head ({len(tests)} skipped or cancelled)"
            if tests
            else f"no CI job at the head is a {kind} of the watched folder"
        )
        return [{"rule": "NO_TESTS", "key": "NO_TESTS", "what": what}], facts
    answer = tests_ran(tests, registered, names, prefer=prefer)
    facts["entries"] = list(answer)
    if answer[0] == "no":
        none = f"the {kind}s ran none of the watched folder's {len(registered)} CTest entries ({answer[1]})"
        if ci_change:
            items.append(
                {
                    "rule": "NO_TESTS",
                    "key": "NO_TESTS",
                    "what": f"{none}, and the PR changes CI workflow files",
                }
            )
        else:
            if not prefer or any(any(p in squash(k) for p in prefer) for k in done):
                why = "its base branch's CI, or the build's settings, leave them out"
            else:  # only other projects' test jobs ran: the folder's own did not run in this CI run
                why = (
                    f"no {kind} named after the watched folder or its project ran (a re-run may start them, "
                    "else its base branch's CI does not run them)"
                )
            items.append(
                {
                    "rule": "BASE",
                    "key": "BASE",
                    "what": f"{none}: {why}; the PR changes no CI workflow file",
                }
            )
    for arch, via in reached.items():
        if any(covers(c, arch) for c in on):
            continue
        if not any(covers(c, arch) or covers(arch, c) for c in known):
            continue
        shown = "; ".join(
            f"{f}" if f == v else f"{f} (included by {v})" for f, v in via[:VIA_SHOWN]
        )
        more = f" (+{len(via) - VIA_SHOWN} more)" if len(via) > VIA_SHOWN else ""
        items.append(
            {
                "rule": "ARCH",
                "key": f"ARCH:{arch}",
                "what": f"{arch}: the PR reaches it ({shown}{more}) and no {kind} that ran runs on it",
            }
        )
    return items, facts


def items_at(
    cfg: dict,
    last: dict[str, dict],
    facts: dict,
    names: Callable[[dict], list[str] | None] | None = None,
    K: str | None = None,
) -> tuple[list[dict], dict]:
    """`coverage` at a head whose latest attempts are LAST, on the checks' FACTS for that head (read_facts, or
    tools/ci_scope.py's own): the configuration's test pattern, the job logs' CTest entries through NAMES (by default
    a LogNames on cache_dir) and the watched folder K's names first (by default the configuration's). No item, and
    {"note"}, for a PR that changes nothing in the watched folder's project."""
    if not facts.get("in_scope"):
        return [], {"note": "the PR changes nothing in the watched folder's project"}
    K = K or paths.repository_folder(cfg)
    return coverage(
        last,
        test_pattern(cfg),
        registered=set(facts.get("registered") or []),
        names=names or LogNames(cfg, cache_dir(cfg)),
        ci_change=bool(facts.get("ci_change")),
        reached=facts.get("reach") or {},
        prefer=own_names(K),
    )


def split_standing(
    items: list[dict], before: list[dict] | None
) -> tuple[list[dict], list[dict]]:
    """ITEMS as (new, standing): standing when BEFORE (the items at our reviewed head; None when not known) has one
    with the same key."""
    if before is None:
        return items, []
    keys = {b["key"] for b in before}
    return [i for i in items if i["key"] not in keys], [
        i for i in items if i["key"] in keys
    ]
