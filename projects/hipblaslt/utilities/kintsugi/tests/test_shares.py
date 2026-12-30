# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot build made in shares on any hosts and merged into one job.

``--share K/N`` builds the K-th of N shares of a job's libraries into a directory of its
own beside the job; ``--merge-shares N`` makes the job from one complete attempt of every
share. Each command here is a real process of the driver's command with the stub generator
(``share_cases``), so the tests can kill it, hold it and bound their wait for it. What a merge
makes is held to the job one host builds, by the rules of ``parallel_harness``.
"""

import hashlib
import json
import os
import platform
import re
import shutil
import signal

import pytest
from kintsugi.advisor.zeroshot import coverage, freeze

from . import share_cases as cases
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

NAMES = cases.NAMES
REFUSED = cases.REFUSED
# One type with three forms; its base libraries are made without the default epilogue, so
# the two forms planned for them get libraries of their own once those are built.
FORMS = {"forms": {"names": ["Activation", "UseBias=1", "OutputAmaxD"], "epilogue": False}}
VARIANTS = ["--variant", "epilogue", "--variant", "amax"]
LATE = ["Activation", "UseBias=1"]


class Commands:
    """The commands of one test; whatever is left of them ends with it."""

    def __init__(self, directory, notes=None):
        self.directory, self.notes, self.started = directory, notes, []

    def start(self, arguments, steer=None, **options):
        """Start a command. It leaves its notes where ``steer`` says, else in the
        directory of these commands' notes, where ``did`` reads what it says it did."""
        log = self.directory / f"command-{len(self.started)}.log"
        if self.notes is not None and "notes" not in (steer or {}):
            steer = dict(steer or {}, notes=str(self.notes))
        process = cases.start(arguments, log.with_suffix(".json"), log=log, steer=steer, **options)
        process.log, process.result = log, log.with_suffix(".json")
        process.notes = (steer or {}).get("notes")
        self.started.append(process)
        return process

    def did(self, process):
        """``cases.did`` of a command that has ended."""
        return cases.did(process.notes, process.pid)

    def finish(self, process, timeout=240.0):
        return cases.finish(process, process.result, process.log, timeout)

    def run(self, arguments, **options):
        return self.finish(self.start(arguments, **options))

    def wait(self, condition, what):
        """``cases.until``; if the wait runs out, what every command said is printed."""
        try:
            cases.until(condition, what)
        except BaseException:
            for process in self.started:
                print(
                    f"--- {process.log.name} (ended: {process.poll()})\n{cases.said(process.log)}"
                )
            raise

    def built(self, arguments, **options):
        """The status of a command that must not be refused."""
        process = self.start(arguments, **options)
        status = self.finish(process)
        assert status != REFUSED, cases.said(process.log)
        return status

    def end(self):
        left = []
        for process in self.started:
            try:
                cases.kill(process)
            except BaseException as error:  # noqa: BLE001 - the others are ended first
                left.append(error)
        if left:
            raise left[0]


@pytest.fixture
def run(tmp_path, tmp_path_factory):
    commands = Commands(tmp_path, tmp_path_factory.mktemp("did"))  # not beside a job
    yield commands
    commands.end()


@pytest.fixture
def notes(tmp_path_factory):
    """The directory the processes of the test leave their notes in. It is not beside a job,
    because a command's session guard denies the directories there."""
    return tmp_path_factory.mktemp("notes")


def _build(job, *more):
    """The arguments of the driver's command for ``job``, two libraries at a time."""
    return ["--arch", cases.ARCH, "--out", str(job), "--workers", "2", "--helpers", "0", *more]


def _share(job, share, of, *more):
    return _build(job, *more, cases.SHARE, f"{share}/{of}")


def _merge(job, of, *more):
    return _build(job, *more, cases.MERGE, str(of))


@pytest.fixture(scope="module")
def single(tmp_path_factory):
    """The job one host builds of NAMES. Returns where it is, the status of its command, and
    ``cases.comparable`` of it."""
    directory = tmp_path_factory.mktemp("single")
    commands = Commands(directory)
    try:
        job = directory / "job"
        status = commands.run(_build(job))
        assert status != REFUSED and freeze.verify(job)["status"] == "verified"
        return job, status, cases.comparable(job)
    finally:
        commands.end()


def _shared(run, job, of, steer=None, last_first=True):
    """Build every share of ``job``, all at once, the last one started first; each then has
    one attempt, which is complete, and nothing of the job is there."""
    order = sorted(range(1, of + 1), reverse=last_first)
    started = {share: run.start(_share(job, share, of), steer=steer) for share in order}
    for share, process in started.items():
        assert run.finish(process) != REFUSED, cases.said(process.log)
        assert len(cases.attempts(job, share, of)) == len(cases.complete(job, share, of)) == 1
    assert not job.exists()
    return started


def _attempt(job, share, of):
    (found,) = cases.complete(job, share, of)
    return found


def _copied(job, attempt):
    """Whether every logic file, record and audit of ``attempt`` is, byte for byte, the
    job's file of that name (a library's directory and the file in it)."""
    files = [
        path
        for path in (attempt / cases.TREE).rglob("*")
        if path.is_file() and path.suffix in (".yaml", ".json")
    ]
    assert files, attempt
    kept = [job / path.parent.name / path.name for path in files]
    return all(
        mine.is_file() and mine.read_bytes() == path.read_bytes() for mine, path in zip(kept, files)
    )


def _named(text, share, of):
    """Whether ``text`` says to build the share ``share`` of ``of`` again, as in "build again
    share 2 (why), 3 (why) of N"."""
    found = re.search(r"build again shares? (.*) of (\d+)", text, re.S)
    if not found or int(found.group(2)) != of:
        return False
    return re.search(rf"(^|, ){share} \(", found.group(1)) is not None


def _part(job, share):
    """What the ``shards`` section of the job record says of the share ``share``."""
    return next(part for part in cases.record(job)["shards"]["parts"] if part["share"] == share)


def _within(path, *directories):
    """Whether ``path`` is one of ``directories`` or lies inside one."""
    return any(path == str(found) or path.startswith(f"{found}/") for found in directories)


def _touched(run, process, audits=()):
    """Every path the command ``process`` says it touched. Those are the ones its session
    guard lists as opened, the ones the guards of its libraries list (``audits`` are their
    audit files), and the ones its process made, removed, renamed or linked."""
    found = run.did(process)
    paths = set(found["opened"] or ())
    for audit in audits:
        paths.update(json.loads(audit.read_text())["paths"])
    paths.update(path for _, *places in found["changed"] for path in places if path)
    return paths


def _refused(run, job, of, names=(), more=()):
    """A merge of ``job`` that must be refused. It makes no job, changes no file of a
    share, and says which shares (``names``) to build again. By its own word it opened
    nothing where the job would be, and made, removed and renamed nothing in the
    directory that holds the job and its shares. ``more`` holds its other arguments."""
    before = cases.listing(cases.shares(job))
    merge = run.start(_merge(job, of, *more))
    assert run.finish(merge) == REFUSED, cases.said(merge.log)
    assert not job.exists()
    assert cases.listing(cases.shares(job)) == before
    found = run.did(merge)
    assert [path for path in found["opened"] or () if _within(path, job)] == []
    changed = [
        change
        for change in found["changed"]
        if any(_within(path, job.parent) for path in change[1:] if path)
    ]
    assert changed == []
    said = cases.said(merge.log)
    assert all(_named(said, share, of) for share in names), said
    return said


# --- the job is the one a host builds ----------------------------------------------------------


def test_two_builds_on_one_host_are_one_job_by_the_rules_a_merge_is_held_to(tmp_path, run, single):
    """What the comparison of this file leaves out is nothing two builds of one request
    differ in. Every other test stands on that."""
    _, status, expected = single
    job = tmp_path / "job"
    assert run.run(_build(job)) == status
    assert cases.comparable(job) == expected


@needs_generator
def test_two_builds_with_late_form_libraries_are_one_job_by_those_rules(tmp_path, run):
    first, second = tmp_path / "first" / "job", tmp_path / "second" / "job"
    statuses = [run.run(_build(job, *VARIANTS), steer=FORMS) for job in (first, second)]
    assert statuses[0] == statuses[1] != REFUSED
    assert cases.comparable(first, stub=False) == cases.comparable(second, stub=False)
    assert _late(first) == sorted(LATE)


@pytest.mark.parametrize("of", [1, 2, 3, 5, 13])
def test_shares_built_in_any_order_and_merged_are_the_job_one_host_builds(
    tmp_path, run, notes, single, of
):
    """N shares, built at once and started last first, then merged (with thirteen shares of
    twelve libraries one is empty). Every library is in exactly one share and was started
    once, there; the shares differ by one library at most, as cards dealt round do; and
    the merged job is the job of one host, in its record, every library record, every logic
    file and a freeze that verifies."""
    single_job, status, expected = single
    job = tmp_path / "job"
    started = _shared(run, job, of, steer={"notes": str(notes)})
    held = {share: cases.built(_attempt(job, share, of)) for share in started}
    # Each library in one share, which is where it was started, once.
    assert sorted(name for found in held.values() for name in found) == sorted(NAMES)
    ran = {share: cases.ran(notes, process.pid) for share, process in started.items()}
    assert ran == {share: dict.fromkeys(found, 1) for share, found in held.items()}
    # Dealt round by the numbers the plan gives the libraries, number i to share i mod N + 1.
    numbers = {share: sorted(found.values()) for share, found in held.items()}
    assert sorted(n for found in numbers.values() for n in found) == list(range(len(NAMES)))
    assert all(n % of + 1 == share for share, found in numbers.items() for n in found)
    kept = cases.listing(cases.shares(job))
    assert run.run(_merge(job, of), steer={"notes": str(notes)}) == status
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"
    section = cases.record(job)["shards"]
    assert section["shares"] == of and "shards" not in cases.record(single_job)
    assert [part["share"] for part in section["parts"]] == list(range(1, of + 1))
    assert all(part["passed_over"] == [] for part in section["parts"])
    assert all(_copied(job, _attempt(job, share, of)) for share, found in held.items() if found)
    # The merge built no library of a share again, and left the shares as they were.
    assert cases.ran(notes) == dict.fromkeys(NAMES, 1)
    assert cases.listing(cases.shares(job)) == kept


def _late(job):
    """The forms of LATE that ``job`` has a library of."""
    types = {row["type"] for row in cases.record(job)["libraries"]}
    return sorted(name for name in LATE if any(found.endswith(f"+{name}") for found in types))


@needs_generator
def test_the_form_libraries_planned_after_the_first_are_built_by_the_merge(tmp_path, run):
    """A build on one host plans two form libraries only once its base libraries are
    built, and builds them in a second pass. No share builds them or holds them. The
    merge does, and its job is that build's."""
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    status = run.built(_build(alone, *VARIANTS), steer=FORMS)
    assert _late(alone) == sorted(LATE)
    for share in (2, 1):
        run.built(_share(job, share, 2, *VARIANTS), steer=FORMS)
    records = [json.loads(path.read_text()) for path in cases.shares(job).rglob("record_*.json")]
    assert records and not [r["type"] for r in records if r["type"].split("+")[-1] in LATE]
    assert run.run(_merge(job, 2, *VARIANTS), steer=FORMS) == status
    assert _late(job) == sorted(LATE)
    assert cases.comparable(job, stub=False) == cases.comparable(alone, stub=False)
    assert freeze.verify(job)["status"] == freeze.verify(alone)["status"] == "verified"


# --- what a merge refuses ------------------------------------------------------------------------


def _one(directory, pattern):
    """A file of an attempt, the first by name that matches ``pattern``."""
    found = sorted(path for path in directory.rglob(pattern) if path.is_file())
    assert found, (pattern, sorted(cases.listing(directory)))
    return found[0]


def _changed(path):
    with open(path, "ab") as file:
        file.write(b"\n")


# The stub's own mark of a finished library, a file of the attempt that is no library's.
MARK = ".stub-finished-*"
CHANGED = {
    "a-logic-file-changed": lambda attempt: _changed(_one(attempt, "*.yaml")),
    "a-record-changed": lambda attempt: _changed(_one(attempt, "record_*.json")),
    "an-audit-changed": lambda attempt: _changed(_one(attempt, "audit/*.json")),
    "an-outcome-cut-short": lambda attempt: (attempt / cases.OUTCOME).write_bytes(
        (attempt / cases.OUTCOME).read_bytes()[:40]
    ),
    "an-outcome-that-is-no-json": lambda attempt: (attempt / cases.OUTCOME).write_text("{]\n"),
    "an-outcome-removed": lambda attempt: (attempt / cases.OUTCOME).unlink(),
    "a-file-its-outcome-does-not-list": lambda attempt: (
        attempt / cases.TREE / "more.yaml"
    ).write_text("a: 1\n"),
    "a-file-it-does-not-publish-removed": lambda attempt: _one(attempt, MARK).unlink(),
    "a-file-it-does-not-publish-changed": lambda attempt: _changed(_one(attempt, MARK)),
    "its-session-audit-removed": lambda attempt: (attempt / cases.AUDIT).unlink(),
}


@pytest.mark.parametrize("how", list(CHANGED))
def test_a_merge_refuses_a_share_that_is_not_what_its_outcome_says(tmp_path, run, how):
    """Both shares are built and complete; then one file of the first is changed or
    removed (a library's, or one the share keeps for itself), its outcome is cut short,
    made unreadable as JSON or removed, or a file is put beside the ones the outcome
    lists. The merge names that share, makes no job and changes no file."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    CHANGED[how](_attempt(job, 1, 2))
    _refused(run, job, 2, names=[1])


def test_a_merge_refuses_when_a_share_was_never_built(tmp_path, run):
    job = tmp_path / "job"
    run.built(_share(job, 2, 2))
    _refused(run, job, 2, names=[1])
    # Nor does it take the shares of another count for its own.
    _refused(run, job, 3, names=[1, 2, 3])


OTHER = {
    "another-scope": ["--type", "a"],
    "another-option": ["--pin", "StreamK=3"],
}


@pytest.mark.parametrize("what", list(OTHER))
def test_a_merge_refuses_a_share_of_another_request(tmp_path, run, what):
    """The first share was built for another request, with other types or another option of
    the search. It is complete, and its plan is not the merge's."""
    job = tmp_path / "job"
    run.built(_share(job, 2, 2))
    run.built(_share(job, 1, 2, *OTHER[what]))
    assert len(cases.complete(job, 1, 2)) == 1
    _refused(run, job, 2, names=[1])


OTHER_HOST = {
    "another-package": {"package": "0" * 64},
    "another-setting": {"settings": {"KINTSUGI_SCORER": "0" * 64}},
    "another-processor": {"cpu": "another processor"},
}


@pytest.mark.parametrize("part", list(OTHER_HOST))
def test_a_merge_refuses_a_share_of_a_host_that_is_not_like_its_own(tmp_path, run, single, part):
    """The first share was built by a host whose fingerprint differs from the merge's in
    one part. It is refused; a host that differs in its processor alone is taken where the
    merge allows mixed processors, and the job says so."""
    _, status, expected = single
    job = tmp_path / "job"
    run.built(_share(job, 2, 2))
    other = {"fingerprint": OTHER_HOST[part]}
    run.built(_share(job, 1, 2), steer=other)
    assert len(cases.complete(job, 1, 2)) == 1
    _refused(run, job, 2, names=[1])
    mixed = run.start(_merge(job, 2, "--mixed-cpus"))
    if part != "another-processor":
        assert run.finish(mixed) == REFUSED and not job.exists()
        return
    assert run.finish(mixed) == status, cases.said(mixed.log)
    assert cases.record(job)["shards"]["mixed_cpus"] is True
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


def test_an_attempt_that_is_not_what_its_outcome_says_is_passed_over_for_the_next(
    tmp_path, run, single
):
    """The first share has two complete attempts, and a file of the one whose name sorts
    first was changed after its outcome. The merge takes the other, says in the job record
    which it passed over, and makes the job of one host."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    run.built(_share(job, 1, 2))
    first, second = cases.complete(job, 1, 2)
    _changed(_one(first, "*.yaml"))
    assert run.run(_merge(job, 2)) == status
    part = _part(job, 1)
    assert part["nonce"] == second.name
    assert [found["nonce"] for found in part["passed_over"]] == [first.name]
    assert _copied(job, second) and not _copied(job, first)
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


# --- one writer of the job -----------------------------------------------------------------------


@pytest.mark.parametrize("there", ["empty", "a-finished-job", "half-made"])
def test_a_merge_into_a_directory_that_exists_is_refused_before_it_reads_a_share(
    tmp_path, run, notes, single, there
):
    """The job directory exists, either empty, as the finished job of another build, or with
    a file in it. The merge is refused, opens and lists nothing of the shares, and changes
    nothing."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    if there == "a-finished-job":
        assert run.run(_build(job)) == single[1]
    else:
        job.mkdir()
        if there == "half-made":
            (job / "scope.json").write_text("{}\n")
    before = cases.listing(job), cases.listing(cases.shares(job))
    steer = {"notes": str(notes), "watch": [str(cases.shares(job))]}
    merge = run.start(_merge(job, 2), steer=steer)
    assert run.finish(merge) == REFUSED, cases.said(merge.log)
    assert cases.watched(notes) == []
    assert (cases.listing(job), cases.listing(cases.shares(job))) == before


def test_two_merges_started_at_once_make_one_job(tmp_path, run, notes, single):
    """Both have read the shares and are held where they make the job directory, then go
    on together. One makes the job, the job of one host; the other is refused."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    go = tmp_path / "go"
    steer = {"notes": str(notes), "pause": [str(job), str(go)]}
    merges = [run.start(_merge(job, 2), steer=steer) for _ in range(2)]
    run.wait(lambda: len(cases.paused(notes)) == 2, "both merges to come to the job directory")
    assert not job.exists()
    kept = cases.listing(cases.shares(job))
    go.touch()
    assert sorted(run.finish(merge) for merge in merges) == sorted([status, REFUSED])
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"
    assert cases.listing(cases.shares(job)) == kept


# --- attempts ----------------------------------------------------------------------------------


def test_of_two_complete_attempts_of_a_share_the_first_by_name_is_merged(tmp_path, run, single):
    """The first share is built twice, into two directories, both complete. The merge takes
    the one whose name sorts first, says so in the job record, and makes the job of one host."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    run.built(_share(job, 1, 2))
    first, second = cases.complete(job, 1, 2)
    assert run.run(_merge(job, 2)) == status
    part = _part(job, 1)
    assert part["nonce"] == first.name and part["passed_over"] == []
    assert second.name not in json.dumps(cases.record(job)["shards"])
    assert _copied(job, first) and not _copied(job, second)
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


@pytest.mark.parametrize("alone", [True, False], ids=["the-command-alone", "its-whole-session"])
def test_a_share_that_was_killed_is_built_again_and_its_directory_is_never_read(
    tmp_path, run, notes, single, alone
):
    """The command of the first share is killed while its libraries run, either by itself,
    its libraries living on, or with every process it started. It left no outcome, so the
    merge names the share and makes nothing. The share is built again, in a new directory,
    and the merge makes the job of one host without opening anything of the dead one, in
    which a file cannot even be read."""
    _, status, expected = single
    job = tmp_path / "job"
    release = tmp_path / "release"
    run.built(_share(job, 2, 2))
    held = {"notes": str(notes), "hold": NAMES, "release": str(release)}
    dying = run.start(_share(job, 1, 2), steer=held)
    run.wait(lambda: cases.held(notes, dying.pid), "the share to hold a library")
    running = {note["pid"] for note in cases.held(notes, dying.pid)}
    cases.kill(dying, alone=alone)
    if alone:
        # Libraries that lost their command go on by themselves and write what they made.
        run.wait(
            lambda: running <= {note["pid"] for note in cases.ended(notes)},
            "the libraries the command left to end their work",
        )
    cases.kill(dying)  # with whatever of its session is left
    (dead,) = cases.attempts(job, 1, 2)
    assert not (dead / cases.OUTCOME).exists()
    _refused(run, job, 2, names=[1])
    run.built(_share(job, 1, 2))
    (again,) = cases.complete(job, 1, 2)
    assert again != dead and len(cases.attempts(job, 1, 2)) == 2
    hidden = dead / "not-to-be-read.yaml"
    hidden.write_text("a: 1\n")
    hidden.chmod(0)
    watching = {"notes": str(notes), "watch": [str(dead)]}
    merge = run.start(_merge(job, 2), steer=watching)
    assert run.finish(merge) == status, cases.said(merge.log)
    # Whether the dead attempt has an outcome is all the merge may ask of it.
    assert [path for path in cases.watched(notes) if not path.endswith(f"/{cases.OUTCOME}")] == []
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


# --- the audit of a share's session ---------------------------------------------------------------


def test_a_read_a_share_s_session_was_refused_is_in_the_verdict_of_the_merged_job(
    tmp_path, run, notes
):
    """The command of one share opens a file its session guard denies. The merged job has
    the verdict status of a build on one host whose command did the same and is not
    library-free, as that one is not; its record says which share's session it was, with
    the sha256 of that session's audit, and the audit names the file."""
    release = tmp_path / "release"
    steer = {"notes": str(notes), "hold": NAMES, "release": str(release)}
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    opening = {}
    for place in (alone, job):  # an earlier job beside each, which a session must not read
        denied = place.parent / "earlier-job" / "library.yaml"
        denied.parent.mkdir(parents=True)
        denied.write_text("a: 1\n")
        opening[place] = dict(steer, refuse=str(denied))
    commands = [
        run.start(_build(alone), steer=opening[alone]),
        run.start(_share(job, 1, 2), steer=opening[job]),
        run.start(_share(job, 2, 2), steer=steer),
    ]
    # Each command holds its libraries until the two that open the file have done it.
    run.wait(lambda: len(cases.refusals(notes)) == 2, "both sessions to be refused the file")
    assert [note["denied"] for note in cases.refusals(notes)] == ["PermissionError"] * 2
    release.touch()
    statuses = [run.finish(command) for command in commands]
    assert REFUSED not in statuses
    assert run.run(_merge(job, 2)) == statuses[0]

    def answer(found):
        verdict = cases.record(found)["verdict"]
        return verdict["status"], any(r.startswith("file-read audit") for r in verdict["reasons"])

    assert answer(job) == answer(alone) == (cases.record(alone)["verdict"]["status"], True)
    session, clean = _part(job, 1)["session"], _part(job, 2)["session"]
    assert session["violations"] >= 1 and session["clean"] is False
    assert clean["violations"] == 0 and clean["clean"] is True
    audit = _attempt(job, 1, 2) / cases.AUDIT
    assert session["sha256"] == hashlib.sha256(audit.read_bytes()).hexdigest()
    assert opening[job]["refuse"] in audit.read_text()


# --- the command ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        [cases.SHARE, "0/2"],
        [cases.SHARE, "3/2"],
        [cases.SHARE, "1/0"],
        [cases.SHARE, "1"],
        [cases.SHARE, "a/b"],
        [cases.SHARE, "1/2/3"],
        [cases.SHARE, "-1/2"],
        [cases.MERGE, "0"],
        [cases.MERGE, "two"],
        [cases.SHARE, "1/2", cases.MERGE, "2"],
    ],
    ids=lambda arguments: " ".join(arguments).replace("--", "").replace("/", "-of-"),
)
def test_the_command_refuses_a_share_or_a_merge_it_cannot_mean(tmp_path, run, arguments):
    """A share is K/N with 1 <= K <= N, a merge has a count, and a command is one or the
    other. What is refused makes neither the job nor a directory of shares."""
    job = tmp_path / "job"
    assert run.run(_build(job, *arguments)) == REFUSED
    assert not job.exists() and not cases.shares(job).exists()


def test_a_share_is_refused_where_the_job_exists(tmp_path, run):
    """A job that exists is not a place for a share of it, so nothing is made."""
    job = tmp_path / "job"
    job.mkdir()
    assert run.run(_share(job, 1, 2)) == REFUSED
    assert not cases.shares(job).exists() and cases.listing(job) == {}


def test_a_share_writes_into_its_own_directory_and_nowhere_else(tmp_path, run):
    """Another share of the job and an earlier attempt of this one are there. Beside the
    directory of its attempt a share leaves the place it was started in as it found it,
    and its outcome is the file written last. By the word of its own guards (its
    session's and each library's) it opened nothing where the job would be, nothing of
    the other share and nothing of the earlier attempt; nor did its process make, remove
    or rename anything there, or anything in its own directory once the outcome was.
    A library's guard writes its audit in the names of the job, so a path of the job that it
    lists and did not refuse is the path of that name in the attempt's own tree."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "kept.txt").write_text("as it was\n")
    job = work / "job"
    run.built(_share(job, 2, 2))
    run.built(_share(job, 1, 2))
    (earlier,) = cases.attempts(job, 1, 2)
    before = cases.listing(work)
    share = run.start(_share(job, 1, 2))
    assert run.finish(share) != REFUSED, cases.said(share.log)
    (attempt,) = [found for found in cases.attempts(job, 1, 2) if found != earlier]
    assert not job.exists()
    after = cases.listing(work)
    inside = f"{attempt.relative_to(work).as_posix()}/"
    assert {name: what for name, what in after.items() if not name.startswith(inside)} == before
    files = [path for path in attempt.rglob("*") if path.is_file()]
    newest = max(files, key=lambda path: (path.stat().st_mtime_ns, path.name == cases.OUTCOME))
    assert newest == attempt / cases.OUTCOME
    audits = sorted((attempt / cases.TREE).rglob("audit/*.json"))
    assert len(audits) == len(cases.built(attempt))
    others = [job, cases.shares(job) / "2-of-2", earlier]
    assert sorted(path for path in _touched(run, share) if _within(path, *others)) == []
    # In each library's audit no read was refused, the job itself is denied, and what it
    # lists under the job's name is read back into the tree the library wrote.
    tree, listed = str(attempt / cases.TREE / job.name), []
    for audit in audits:
        document = json.loads(audit.read_text())
        assert document["violations"] == [] and str(job) in document["denied_roots"], audit
        listed += [
            tree + path[len(str(job)) :] if _within(path, job) else path
            for path in document["paths"]
        ]
    assert sorted(path for path in listed if _within(path, *others)) == []
    # The outcome gets its name by one step, a link or a renaming, and from then on the
    # process makes and renames nothing in the attempt.
    changes = [
        change
        for change in run.did(share)["changed"]
        if any(_within(path, attempt) for path in change[1:] if path)
    ]
    named = [
        index
        for index, change in enumerate(changes)
        if change[0] in ("link", "rename", "replace") and change[-1] == str(attempt / cases.OUTCOME)
    ]
    assert len(named) == 1, changes
    later = changes[named[0] + 1 :]
    assert [change for change in later if change[0] not in ("remove", "unlink")] == []


def test_a_share_refuses_to_run_where_its_directory_cannot_be_made(tmp_path, run, notes):
    """No directory can be made in the directory of the share's attempts, as in one the
    command may not write (its system says so here, whoever runs the test). The share is
    refused, starts no library and leaves nothing."""
    job = tmp_path / "job"
    closed = cases.shares(job) / "1-of-2"
    closed.mkdir(parents=True)
    share = run.start(_share(job, 1, 2), steer={"notes": str(notes), "closed": str(closed)})
    assert run.finish(share) == REFUSED, cases.said(share.log)
    assert cases.starts(notes) == []
    assert list(closed.iterdir()) == [] and not job.exists()


def test_what_a_killed_command_left_is_ended_with_it(tmp_path, run, notes):
    """The fixtures promise that a command that is killed with its session leaves no
    process of it."""
    release = tmp_path / "never"
    steer = {"notes": str(notes), "hold": NAMES, "release": str(release)}
    build = run.start(_build(tmp_path / "job"), steer=steer)
    run.wait(lambda: cases.held(notes, build.pid), "the build to hold a library")
    running = [note["pid"] for note in cases.held(notes, build.pid)]
    assert all(cases.alive(pid) for pid in running)
    os.kill(build.pid, signal.SIGSTOP)  # a stopped command is ended like a running one
    cases.kill(build)
    assert cases.members(build.pid) == [] and not any(cases.alive(pid) for pid in running)


# --- shares that were changed, misplaced or built for another job ---------------------------------


def _edited(attempt, change):
    """Write the outcome of ``attempt`` again after ``change`` was applied to its document."""
    path = attempt / cases.OUTCOME
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def _strings(value):
    """Every text in a JSON value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_an_outcome_relabelled_with_the_merge_s_plan_brings_in_no_other_pins(tmp_path, run):
    """The first share was built for the same job with another pin, and is complete. Its
    outcome then gets the plan digest the merge asks for; its records and files are as
    they were. The libraries of another request are not merged."""
    job = tmp_path / "job"
    run.built(_share(job, 2, 2))
    run.built(_share(job, 1, 2, "--pin", "StreamK=3"))
    plan = cases.outcome(_attempt(job, 2, 2))["plan"]
    assert cases.outcome(_attempt(job, 1, 2))["plan"] != plan
    _edited(_attempt(job, 1, 2), lambda document: document.update(plan=plan))
    _refused(run, job, 2, names=[1])


def test_an_outcome_that_calls_a_session_clean_beside_an_audit_that_is_not_is_not_believed(
    tmp_path, run, notes
):
    """The command of the first share opened a file its guard denies, and its audit says
    so. Its outcome is then made to state no violation; the audit and its sha256 stay. The
    merge refuses the share, or the job it makes is not library-free."""
    job = tmp_path / "job"
    denied = tmp_path / "earlier-job" / "library.yaml"
    denied.parent.mkdir()
    denied.write_text("a: 1\n")
    release = tmp_path / "release"
    steer = {"notes": str(notes), "hold": NAMES, "release": str(release)}
    commands = [
        run.start(_share(job, 1, 2), steer=dict(steer, refuse=str(denied))),
        run.start(_share(job, 2, 2), steer=steer),
    ]
    run.wait(lambda: len(cases.refusals(notes)) == 1, "the session to be refused the file")
    release.touch()
    assert REFUSED not in [run.finish(command) for command in commands]
    attempt = _attempt(job, 1, 2)
    assert cases.outcome(attempt)["session"]["violations"] >= 1
    assert str(denied) in (attempt / cases.AUDIT).read_text()
    _edited(attempt, lambda document: document["session"].update(violations=0, clean=True))
    merge = run.start(_merge(job, 2))
    if run.finish(merge) == REFUSED:
        assert not job.exists()
    else:
        reasons = cases.record(job)["verdict"]["reasons"]
        assert any(reason.startswith("file-read audit") for reason in reasons), reasons


def test_two_library_audits_exchanged_in_a_share_are_not_merged(tmp_path, run):
    """Two libraries of a complete share get each other's audit, and the outcome is made to
    state the exchanged sha256 everywhere. Each audit is still a clean audit of some
    library, and not of the library it is filed under, so the share is refused."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    attempt = _attempt(job, 1, 2)
    first, second = sorted((attempt / cases.TREE).rglob("audit/*.json"))[:2]
    one, two = first.read_bytes(), second.read_bytes()
    first.write_bytes(two)
    second.write_bytes(one)
    was, now = hashlib.sha256(one).hexdigest(), hashlib.sha256(two).hexdigest()

    def exchanged(text):
        return text.replace(was, "<>").replace(now, was).replace("<>", now)

    text = (attempt / cases.OUTCOME).read_text()
    assert was != now and was in text and now in text
    document = json.loads(exchanged(text))
    # Where the records are files of the attempt, what they say of the audits follows.
    for kept in sorted(attempt.glob("records/*.json")):
        said = kept.read_text()
        if exchanged(said) != said:
            kept.write_text(exchanged(said))
            name = kept.relative_to(attempt).as_posix()
            document["files"][name]["sha256"] = hashlib.sha256(kept.read_bytes()).hexdigest()
    (attempt / cases.OUTCOME).write_text(json.dumps(document))
    _refused(run, job, 2, names=[1])


def _seen(job):
    """What a job is, where two jobs of the fixtures may differ in a file no record names.
    Returns its verdict, its libraries' outcomes, whether its freeze verifies, and its files."""
    found = cases.record(job)
    names = sorted(name for name in cases.listing(job) if not name.startswith("."))
    rows = [(row["type"], row["layout"], row["outcome"]) for row in found["libraries"]]
    return found["verdict"], rows, freeze.verify(job)["status"], names


def test_a_logic_file_a_failed_library_left_is_treated_as_on_one_host(tmp_path, run):
    """A library that fails leaves a logic file its record does not report. A build on one
    host has that file in its job, and its freeze answers to it. The merged job has the
    same files, the same verdict and the same answer of the freeze."""
    steer = {"leftover": ["refused NN"]}
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    status = run.built(_build(alone), steer=steer)
    for share in (2, 1):
        run.built(_share(job, share, 2), steer=steer)
    merge = run.start(_merge(job, 2), steer=steer)
    assert run.finish(merge) == status, cases.said(merge.log)
    assert _seen(job) == _seen(alone)


def _call(**asked):
    """The arguments that make a command's process call ``driver.build_all`` itself."""
    return [
        cases.CALL,
        json.dumps(
            {name: str(value) if name in ("job", "out") else value for name, value in asked.items()}
        ),
    ]


DIFFERENT = {
    "another-request": ({"request": {"asked_by": "one"}}, {"request": {"asked_by": "another"}}),
    "another-deny-list": ({"deny": []}, {"deny": ["/a/root/the/merge/denies"]}),
}


@pytest.mark.parametrize("what", list(DIFFERENT))
def test_a_merge_refuses_shares_a_caller_built_for_another_request_or_deny_list(
    tmp_path, run, what
):
    """A Python caller builds both shares, then merges with a request that differs outside
    its constraints, or with another list of roots its libraries must not read. The job
    would seal the merge's request and rules over libraries built under the shares'."""
    shares, merge = DIFFERENT[what]
    job = tmp_path / "job"
    for share in (2, 1):
        run.built(_call(job=job, share=[share, 2], **shares))
    merging = run.start(_call(job=job, merge=2, **merge))
    assert run.finish(merging) == REFUSED, cases.said(merging.log)
    assert not job.exists()


def test_a_merge_of_one_job_into_the_directory_of_another_is_refused(tmp_path, run):
    """``build_all`` is given one directory and the merge of another job's shares. Nothing
    is made in either."""
    job, other = tmp_path / "job", tmp_path / "other"
    for share in (2, 1):
        run.built(_share(job, share, 2))
    before = cases.listing(cases.shares(job))
    merging = run.start(_call(job=job, out=other, merge=2))
    assert run.finish(merging) == REFUSED, cases.said(merging.log)
    assert not job.exists() and not other.exists()
    assert cases.listing(cases.shares(job)) == before


def test_a_build_that_began_before_a_merge_made_the_job_writes_nothing_into_it(
    tmp_path, run, notes, single
):
    """A build on one host of the same directory is held where it makes the job directory.
    The merge then makes the job, whole. The build goes on and is refused, and the job is
    the merge's, file for file."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    go = tmp_path / "go"
    plain = run.start(_build(job), steer={"notes": str(notes), "pause": [str(job), str(go)]})
    run.wait(lambda: plain.pid in cases.paused(notes), "the build to come to the job directory")
    assert run.run(_merge(job, 2)) == status
    before = cases.listing(job)
    go.touch()
    assert run.finish(plain) == REFUSED, cases.said(plain.log)
    assert cases.listing(job) == before
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


LINKED = ["its-shares", "a-share", "an-attempt", "a-file-linked-twice", "a-file-of-two-attempts"]


@pytest.mark.parametrize("what", LINKED)
def test_a_merge_refuses_shares_it_reaches_through_a_link(tmp_path, tmp_path_factory, run, what):
    """The directory of the shares, the directory of one share or the directory of its
    attempt is a link to where the files really are (not beside the job, where the merge's
    guard would refuse them anyway); or a file of the attempt has a second name there, or
    is at once a file of another attempt of the share. Nothing of it is merged."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    aside = tmp_path_factory.mktemp("aside")
    home, attempt = cases.shares(job), _attempt(job, 1, 2)
    moved = {"its-shares": home, "a-share": home / "1-of-2", "an-attempt": attempt}.get(what)
    if what == "a-file-of-two-attempts":
        run.built(_share(job, 1, 2))
        first, second = cases.complete(job, 1, 2)
        name = _one(first, "*.yaml").relative_to(first)
        (second / name).unlink()
        os.link(first / name, second / name)
    elif moved is None:
        os.link(_one(attempt, "*.yaml"), aside / "kept.yaml")
    else:
        moved.rename(aside / moved.name)
        moved.symlink_to(aside / moved.name, target_is_directory=True)
    merge = run.start(_merge(job, 2))
    assert run.finish(merge) == REFUSED, cases.said(merge.log)
    assert not job.exists()


def test_a_share_is_refused_where_the_directory_of_the_shares_is_a_link(
    tmp_path, tmp_path_factory, run
):
    """A share makes its directory in a real directory beside the job, not through a link
    someone put there."""
    job = tmp_path / "job"
    real = tmp_path_factory.mktemp("elsewhere")
    cases.shares(job).symlink_to(real, target_is_directory=True)
    share = run.start(_share(job, 1, 2))
    assert run.finish(share) == REFUSED, cases.said(share.log)
    assert cases.listing(real) == {} and not job.exists()


def _paths(text):
    """The absolute paths a text names."""
    return re.findall(r"(?<![\w.~/-])/[\w.+~-]+(?:/[\w.+~-]+)*", text)


def test_the_shards_section_holds_no_host_name_and_no_path_outside_the_job(tmp_path, run):
    """What a merged job seals of its shares says nothing of the machines that built them
    and names no path but the job's. Here the hosts' guards state a path outside it, and
    an attempt that is passed over states the path of another job. Read from the bytes the
    freeze sealed."""
    stated = {"guard": {"deny_paths": ["/somewhere/outside/the/job"], "logic_root": None}}
    steer = {"fingerprint": stated}
    job = tmp_path / "job"
    for share in (2, 1, 1):
        run.built(_share(job, share, 2), steer=steer)
    first, _ = cases.complete(job, 1, 2)
    _edited(first, lambda document: document.update(job="/another/place/job"))
    run.built(_merge(job, 2), steer=steer)
    check, sealed = freeze.verified(job)
    assert check["status"] == "verified"
    section = json.loads(sealed[freeze.JOB])["shards"]
    assert [found["nonce"] for found in section["parts"][0]["passed_over"]] == [first.name]
    texts, node = list(_strings(section)), platform.node()
    assert node
    hosts = [text for text in texts if node in text]
    outside = [
        found for text in texts for found in _paths(text) if not (found + "/").startswith(f"{job}/")
    ]
    assert (hosts, outside) == ([], [])


@needs_generator
@needs_scorer
def test_the_fingerprint_follows_what_the_generator_takes_from_its_environment(monkeypatch):
    """Two hosts whose generator would not make the same kernels do not state the same
    fingerprint. The cases are the HIP version it is told, and a launcher put before its
    assembler."""
    from kintsugi.advisor.zeroshot import shares

    from .test_budget_synthesis import ARCH

    def stated(**environment):
        with monkeypatch.context() as patch:
            for name, value in environment.items():
                patch.setenv(name, value)
            return shares.fingerprint(ARCH)

    assert stated(ROCM_VERSION="6.4.0") != stated(ROCM_VERSION="7.0.0")
    assert stated() != stated(Tensile_ASM_COMPILER_LAUNCHER="ccache")


# --- forged records, builds beside a merge, and where a command may write -------------------------


def test_a_dataset_is_not_shown_kept_from_a_job_a_share_of_which_ran_unguarded(
    tmp_path, tmp_path_factory, run
):
    """Every command and every library is told to refuse the directory of a dataset. The
    job one host builds shows the dataset kept from its synthesis. A job merged from a
    share a command built and a share a Python caller built under no session guard does
    not, because no audit says what that caller's process read."""
    from kintsugi.advisor.zeroshot import evaluation

    held = tmp_path_factory.mktemp("held")
    suite = held / "suite.csv"
    suite.write_text("m,n,k\n1,2,3\n")
    denying = {"KINTSUGI_LOGIC_ROOT": str(held)}
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    run.built(_build(alone), environment=denying)
    assert (
        evaluation.register_dataset(suite, alone, cases.record(alone))["withheld_from_build"]
        == "proven"
    )
    run.built(_share(job, 2, 2), environment=denying)
    run.built(_call(job=job, share=[1, 2], deny=[str(held)]))
    assert cases.outcome(_attempt(job, 1, 2))["session"] is None
    merge = run.start(_merge(job, 2), environment=denying)
    if run.finish(merge) == REFUSED:
        assert not job.exists()
        return
    found = evaluation.register_dataset(suite, job, cases.record(job))
    assert found["withheld_from_build"] == "unproven", found


def _record(attempt, document, entry):
    """``(record, store)`` of the library ``entry`` of the outcome ``document``. The record
    is in the outcome itself, or it is a file of the attempt that the outcome names and
    lists. ``store()`` puts the record, changed, back where it was."""
    held = entry["record"]
    if isinstance(held, dict):
        return held, lambda: None
    record = json.loads((attempt / held).read_text())

    def store():
        data = json.dumps(record).encode()
        (attempt / held).write_bytes(data)
        document["files"][held]["sha256"] = hashlib.sha256(data).hexdigest()

    return record, store


def _forged(attempt, logic):
    """Make the record of one library of ``attempt`` the short record of a library whose
    worker died, which yet states a built library with the logic file ``logic``. The
    library's own files stay where they are, as files the share does not publish, so every
    file is still the bytes the outcome lists."""

    def change(document):
        found = (_record(attempt, document, entry) for entry in document["libraries"])
        record, store = next(pair for pair in found if pair[0].get("logic_file"))
        for name in record.pop("written"):
            listed = [
                key
                for key in document["files"]
                if key.startswith(f"{cases.TREE}/") and key.endswith(f"/{name}")
            ]
            document["files"][listed[0]]["published"] = False
        record.update(
            error="worker: BrokenProcessPool: its process ended",
            outcome="built",
            logic_file=str(logic),
        )
        store()

    _edited(attempt, change)


def test_a_record_forged_as_a_dead_worker_s_moves_no_file_of_a_share(tmp_path, run):
    """A record of the first share is forged as that of a library whose worker died, and
    names as its logic file a file of the other share. The share is refused, and nothing
    the merge does takes that file from where it is."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    _forged(_attempt(job, 1, 2), _one(_attempt(job, 2, 2), "*.yaml"))
    before = cases.listing(cases.shares(job))
    merge = run.start(_merge(job, 2))
    status = run.finish(merge, timeout=60)
    after = cases.listing(cases.shares(job))
    assert sorted(set(before) - set(after)) == [], cases.said(merge.log)
    assert after == before
    assert status == REFUSED and not job.exists(), cases.said(merge.log)
    assert _named(cases.said(merge.log), 1, 2)


@needs_generator
def test_a_record_forged_as_a_dead_worker_s_does_not_make_the_merge_wait_for_a_pipe(tmp_path, run):
    """In a job with forms the merge reads the header of every built library's logic
    file, to plan the libraries of the forms. The forged record names a pipe no one writes
    to, in an attempt of the share that was never finished. The share is refused, and the
    merge does not wait."""
    job = tmp_path / "job"
    for share in (2, 1):
        run.built(_share(job, share, 2, *VARIANTS), steer=FORMS)
    dead = cases.shares(job) / "1-of-2" / ("f" * 16) / cases.TREE
    dead.mkdir(parents=True)
    os.mkfifo(dead / "left.yaml")
    _forged(_attempt(job, 1, 2), dead / "left.yaml")
    merge = run.start(_merge(job, 2, *VARIANTS), steer=FORMS)
    assert run.finish(merge, timeout=60) == REFUSED, cases.said(merge.log)
    assert not job.exists()


def test_a_merge_refuses_shares_of_other_pins_also_where_no_library_is_planned(tmp_path, run):
    """The scope names a type the architecture does not serve, so no library is planned, and
    every share is empty. Shares built with a pin are no shares of a merge without it."""
    job = tmp_path / "job"
    scope = ["--type", "a-type-no-one-serves"]
    for share in (2, 1):
        run.built(_share(job, share, 2, *scope, "--pin", "StreamK=3"))
        assert cases.outcome(_attempt(job, share, 2))["libraries"] == []
    _refused(run, job, 2, names=[1, 2], more=scope)


def test_a_merge_refuses_an_attempt_without_a_file_that_it_reaches_through_a_link(
    tmp_path, tmp_path_factory, run
):
    """Of five shares of four libraries the fifth has none, and a Python caller built it
    under no session guard, so that its attempt holds its outcome and nothing else. The
    directory of that attempt is then a link to where the outcome really is. It is not
    merged."""
    job = tmp_path / "job"
    scope = ["--type", "a"]
    denied = str(tmp_path_factory.mktemp("denied"))  # what every build of the job denies
    denying = {"KINTSUGI_LOGIC_ROOT": denied}
    started = [
        run.start(_share(job, share, 5, *scope), environment=denying) for share in (4, 3, 2, 1)
    ]
    for process in started:
        assert run.finish(process) != REFUSED, cases.said(process.log)
    run.built(_call(job=job, share=[5, 5], types=["a"], deny=[denied]))
    attempt = _attempt(job, 5, 5)
    assert cases.outcome(attempt)["files"] == {} and cases.outcome(attempt)["session"] is None
    aside = tmp_path_factory.mktemp("aside")
    attempt.rename(aside / attempt.name)
    attempt.symlink_to(aside / attempt.name, target_is_directory=True)
    merge = run.start(_merge(job, 5, *scope), environment=denying)
    assert run.finish(merge) == REFUSED, cases.said(merge.log)
    assert not job.exists()


# A build on one host of the job directory, as the command and as a Python caller start it.
WRITERS = {
    "the-command": lambda job: _build(job),
    "a-python-caller": lambda job: _call(job=job),
    "the-mcp-call": lambda job: _call(job=job, mcp=True),
}


def _rows(job):
    return [(row["type"], row["layout"], row["outcome"]) for row in cases.record(job)["libraries"]]


@pytest.mark.parametrize("writer", ["a-python-caller", "the-mcp-call"])
def test_a_caller_s_build_that_began_before_a_merge_made_the_job_writes_nothing_into_it(
    tmp_path, run, notes, single, writer
):
    """As for the command, the build of a Python caller, or of the MCP call, is held where
    it makes the job directory, the merge makes the job, and that build goes on. It is
    refused, and the job is the merge's, file for file."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    go = tmp_path / "go"
    steer = {"notes": str(notes), "pause": [str(job), str(go)]}
    plain = run.start(WRITERS[writer](job), steer=steer)
    run.wait(lambda: plain.pid in cases.paused(notes), "the build to come to the job directory")
    assert run.run(_merge(job, 2)) == status
    before = cases.listing(job)
    go.touch()
    assert run.finish(plain) == REFUSED, cases.said(plain.log)
    assert cases.listing(job) == before
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_build_into_the_directory_a_merge_has_just_made_leaves_one_writer(
    tmp_path, run, notes, single, writer
):
    """A merge is held as soon as it has made the job directory, which is empty. A build
    on one host of that directory starts then, and the merge goes on once that build has
    ended. One of the two made the job, whole; the other was refused and wrote nothing."""
    single_job, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    go = tmp_path / "go"
    steer = {"notes": str(notes), "pause": [str(job), str(go), "made"]}
    merge = run.start(_merge(job, 2), steer=steer)
    run.wait(
        lambda: merge.pid in cases.paused(notes) or merge.poll() is not None,
        "the merge to make the job directory",
    )
    made = cases.listing(job)
    other = run.start(WRITERS[writer](job))
    first = run.finish(other)
    left = cases.listing(job)
    go.touch()
    second = run.finish(merge)
    assert sorted([first, second]) == sorted([status, REFUSED]), (
        cases.said(other.log),
        cases.said(merge.log),
    )
    if first == REFUSED:
        assert left == made
        assert cases.comparable(job) == expected
    else:
        assert cases.listing(job) == left and _rows(job) == _rows(single_job)
    assert freeze.verify(job)["status"] == "verified"


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_build_into_a_job_a_merge_made_is_refused_and_writes_nothing(
    tmp_path, run, single, writer
):
    """The job is made and frozen. A build on one host of its directory, started then, is
    refused, and the job is as the merge left it, file for file."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    assert run.run(_merge(job, 2)) == status
    before = cases.listing(job)
    other = run.start(WRITERS[writer](job))
    assert run.finish(other) == REFUSED, cases.said(other.log)
    assert cases.listing(job) == before
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


@pytest.mark.parametrize("command", ["a-share", "the-merge"])
def test_a_pipe_in_an_attempt_that_was_never_finished_holds_no_command_up(tmp_path, run, command):
    """The job lies inside the package (here a directory the command's process takes for
    its package), and an attempt of a share that has no outcome holds a pipe named as a
    Python source. A command states its sources before it starts. It does not wait for
    that pipe, and ends."""
    package = tmp_path / "package"
    (package / "advisor" / "zeroshot").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "advisor" / "zeroshot" / "shipped_patterns.json").write_text("{}\n")
    job = package / "out" / "job"
    dead = cases.shares(job) / "1-of-2" / ("0" * 16)
    dead.mkdir(parents=True)
    os.mkfifo(dead / "x.py")
    arguments = _share(job, 1, 2) if command == "a-share" else _merge(job, 2)
    process = run.start(arguments, steer={"package": str(package)})
    assert run.finish(process, timeout=60) in (0, 1, REFUSED), cases.said(process.log)


@pytest.mark.parametrize("there", ["not-there-yet", "filled-by-a-build"])
def test_a_place_to_keep_the_probes_beside_the_job_changes_no_verdict(tmp_path, run, there):
    """Every command is given a directory beside the job to keep what it probed. A build
    on one host makes it and keeps its probes there. A share and a merge do not use
    theirs, whether it is there (with the probes of such a build) or not. Each says so,
    makes and writes nothing in it, and the merged job is the job of that one host, with
    its verdict."""
    steer = {"cache": True}
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    filled, probed = alone.parent / "probed", job.parent / "probed"
    touched = []

    def answer(found):
        verdict = cases.record(found)["verdict"]
        return verdict["status"], [r for r in verdict["reasons"] if r.startswith("file-read audit")]

    status = run.built(_build(alone), steer=steer, environment={coverage.CACHE_ENV: str(filled)})
    assert cases.listing(filled) != {}
    if there == "filled-by-a-build":
        shutil.copytree(filled, probed)
    before = probed.exists(), cases.listing(probed)
    statuses, told = [], []
    for arguments in (_share(job, 1, 2), _share(job, 2, 2), _merge(job, 2)):
        process = run.start(arguments, steer=steer, environment={coverage.CACHE_ENV: str(probed)})
        statuses.append(run.finish(process))
        assert statuses[-1] != REFUSED, cases.said(process.log)
        assert (probed.exists(), cases.listing(probed)) == before, arguments[-2:]
        said = process.log.read_text(errors="replace").splitlines()
        told.append(any(str(probed) in line or coverage.CACHE_ENV in line for line in said))
        # By the word of its guards, and of its process, it touched nothing of that place.
        audits = sorted(cases.shares(job).rglob("audit/*.json"))
        touched += [path for path in _touched(run, process, audits) if _within(path, probed)]
    assert sorted(set(touched)) == []
    assert statuses[-1] == status
    assert answer(job) == answer(alone)
    assert cases.comparable(job) == cases.comparable(alone)
    # Each of the three said, in a line that names the directory or the variable, that it
    # does not use that place.
    assert told == [True, True, True]


@pytest.mark.parametrize("command", ["a-share", "the-merge"])
@pytest.mark.parametrize("where", ["in-the-job", "in-its-shares"])
def test_a_place_to_keep_the_probes_inside_the_job_or_its_shares_is_refused(
    tmp_path, run, where, command
):
    """The directory to keep the probes in would lie inside the job, or inside the
    directory of its shares. A share and a merge are refused, and have made nothing."""
    work = tmp_path / "work"
    job = work / "job"
    if command == "the-merge":
        _shared(run, job, 2)
    inside = (job if where == "in-the-job" else cases.shares(job)) / "probed"

    def held():
        return sorted(found.relative_to(work).as_posix() for found in work.rglob("*"))

    before = held(), cases.listing(work)
    arguments = _share(job, 1, 2) if command == "a-share" else _merge(job, 2)
    kept = {coverage.CACHE_ENV: str(inside)}
    process = run.start(arguments, steer={"cache": True}, environment=kept)
    assert run.finish(process) == REFUSED, cases.said(process.log)
    assert (held(), cases.listing(work)) == before


def test_a_merge_that_is_refused_makes_no_file_anywhere(tmp_path, run):
    """One share was never built. The merge is given a directory to keep what it probes,
    which is not there. It is refused, and has made no file and no directory."""
    work = tmp_path / "work"
    job = work / "job"
    run.built(_share(job, 2, 2))

    def held():
        return sorted(path.relative_to(work).as_posix() for path in work.rglob("*"))

    before = held(), cases.listing(work)
    kept = {coverage.CACHE_ENV: str(work / "probed")}
    merge = run.start(_merge(job, 2), steer={"cache": True}, environment=kept)
    assert run.finish(merge) == REFUSED, cases.said(merge.log)
    assert (held(), cases.listing(work)) == before
    # Nor did it make and remove one meanwhile, or open anything where it would keep its
    # probes, by the word of its process and of its guard.
    found = run.did(merge)
    changed = [
        change
        for change in found["changed"]
        if any(_within(path, work) for path in change[1:] if path)
    ]
    assert changed == []
    assert [path for path in found["opened"] or () if _within(path, work / "probed")] == []


LARGE_MB = 3  # megabytes each library of the test below adds to its record
# The most an outcome may hold, so much for the share and so much for each library of it.
OUTCOME_BYTES, OUTCOME_BYTES_PER_LIBRARY = 16 << 10, 8 << 10


def test_libraries_with_large_records_leave_small_outcomes_and_merge_as_on_one_host(tmp_path, run):
    """Four libraries whose records hold megabytes each, as the records of a whole
    architecture do. An outcome that held such records would be more than a merge reads.
    The outcome of a share stays small whatever its libraries' records hold, and the merged
    job is the job of one host, those records included."""
    steer, scope = {"large": LARGE_MB}, ["--type", "a"]
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    status = run.built(_build(alone, *scope), steer=steer)
    records = sorted(alone.rglob("record_*.json"))
    assert len(records) == 4 and all(path.stat().st_size > LARGE_MB << 20 for path in records)
    for share in (2, 1):
        run.built(_share(job, share, 2, *scope), steer=steer)
        attempt = _attempt(job, share, 2)
        libraries = len(cases.built(attempt))
        size = (attempt / cases.OUTCOME).stat().st_size
        assert libraries == 2 and size <= OUTCOME_BYTES + OUTCOME_BYTES_PER_LIBRARY * libraries
    merge = run.start(_merge(job, 2, *scope), steer=steer)
    assert run.finish(merge) == status, cases.said(merge.log)
    assert cases.comparable(job) == cases.comparable(alone)
    assert freeze.verify(job)["status"] == "verified"


# The libraries the scorer models, which a build expects to take longest. They are stated
# here so that dealing them first puts libraries into other shares than the plain order does.
MODELLED = ["a NT", "refused TT", "b NN", "b TN", "b TT"]


@pytest.mark.parametrize("of", [2, 5])
def test_the_libraries_expected_to_take_longest_are_dealt_first(tmp_path, run, of):
    """The order is worked out here, from what the test states and by nothing of the
    build. The libraries expected to take longest come first, the others after them, each
    kind in the order of the job's types and their layouts. The library at place i of that
    order is in share i mod N + 1."""
    plain = [f"{label} {layout}" for label in cases.LABELS for layout in fakes.LAYOUTS]
    cost = {name: int(name in MODELLED) for name in plain}
    ordered = sorted(plain, key=lambda name: cost[name], reverse=True)
    expected = {name: place % of + 1 for place, name in enumerate(ordered)}
    assert expected != {name: place % of + 1 for place, name in enumerate(plain)}
    job = tmp_path / "job"
    started = _shared(run, job, of, steer={"modelled": MODELLED})
    dealt = {name: share for share in started for name in cases.built(_attempt(job, share, of))}
    assert dealt == expected


def _restated(attempt, change):
    """Change the record of one built library of ``attempt`` (``change(record)``) and
    bring along all that states it. That is the record file of the library, and its sha256
    in what the record lists as written and in what the outcome lists."""

    def stored(record):
        stated = coverage._decode({key: value for key, value in record.items() if key != "written"})
        return (json.dumps(stated, indent=1, default=str) + "\n").encode()

    def edit(document):
        found = (_record(attempt, document, entry) for entry in document["libraries"])
        record, store = next(pair for pair in found if pair[0].get("logic_file"))
        name = next(name for name in record["written"] if "/record_" in name)
        listed = next(
            key
            for key in document["files"]
            if key.startswith(f"{cases.TREE}/") and key.endswith(f"/{name}")
        )
        assert (attempt / listed).read_bytes() == stored(record)  # the file, as it is written
        change(record)
        (attempt / listed).write_bytes(stored(record))
        digest = hashlib.sha256(stored(record)).hexdigest()
        record["written"][name] = document["files"][listed]["sha256"] = digest
        store()

    _edited(attempt, edit)


@pytest.mark.parametrize("field", ["required_settings", "arch", "search"])
def test_a_record_that_leaves_out_how_its_library_was_built_is_not_merged(tmp_path, run, field):
    """The record of a built library of the first share is edited to leave out the required
    settings it was built with (or its architecture, or its search settings); its record
    file and every sha256 that states it follow. What a record does not state cannot be
    held to the plan, so the share is refused."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    _restated(_attempt(job, 1, 2), lambda record: record.pop(field))
    _refused(run, job, 2, names=[1])


# --- records and files a share may not hold -------------------------------------------------------

RESTATED = {
    # A library of no MX case that its record calls one. The job would count it as such.
    "a-base-library-called-an-mx-one": lambda record: record.update(mx_library=True),
    # A clean audit beside a record that says the guard refused seven reads.
    "another-count-than-its-audit-s": lambda record: record["file_read_audit"].update(
        violations=7, clean=False
    ),
    # A text where the rest of the build reads an object.
    "a-selection-check-that-is-no-object": lambda record: record.update(selection_check="passed"),
}


@pytest.mark.parametrize("what", list(RESTATED))
def test_a_record_that_is_not_what_a_worker_returns_is_refused_before_the_job_is_made(
    tmp_path, run, what
):
    """The record of a built library of the first share is changed, and its record file
    and every sha256 that states it follow. The merge takes no such record. It refuses the
    share, and does so before it makes the job, not while it writes it."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    _restated(_attempt(job, 1, 2), RESTATED[what])
    _refused(run, job, 2, names=[1])


OWN_NAMES = [
    "scope.json",
    "zero-shot-job.json",
    "library-free-audit.json",
    "withdrawn-audit/a.yaml",
]


@pytest.mark.parametrize("name", OWN_NAMES)
def test_a_share_that_holds_a_file_under_a_name_the_build_writes_itself_is_not_merged(
    tmp_path, run, name
):
    """Beside its libraries the first share holds a file under a name the build itself
    writes into a job, and its outcome lists that file as it lists every other. No library
    leaves such a file, so the share is refused, and no job is made of it."""
    job = tmp_path / "job"
    _shared(run, job, 2)
    attempt = _attempt(job, 1, 2)
    top = _one(attempt, "record_*.json").parent.parent  # where the job's own files would be
    planted = top / name
    planted.parent.mkdir(exist_ok=True)
    planted.write_text("{}\n")
    listed = {"sha256": hashlib.sha256(planted.read_bytes()).hexdigest(), "published": False}
    _edited(
        attempt,
        lambda document: document["files"].update(
            {planted.relative_to(attempt).as_posix(): listed}
        ),
    )
    _refused(run, job, 2, names=[1])


def test_what_is_no_attempt_in_the_directory_of_a_share_is_neither_read_nor_named(
    tmp_path, run, notes, single
):
    """Beside its one attempt the directory of the first share holds a file with the name
    of an attempt, and a directory of another name that holds an outcome. Neither is an
    attempt. The merge opens nothing in that directory, counts one attempt, names nothing
    it passed over, and makes the job of one host."""
    _, status, expected = single
    job = tmp_path / "job"
    _shared(run, job, 2)
    place = cases.shares(job) / "1-of-2"
    (place / ("0" * 16)).write_text("no directory\n")
    other = place / "a name that is no attempt's"
    other.mkdir()
    (other / cases.OUTCOME).write_text("{}\n")
    merge = run.start(_merge(job, 2), steer={"notes": str(notes), "watch": [str(other)]})
    assert run.finish(merge) == status, cases.said(merge.log)
    assert cases.watched(notes) == []
    part = _part(job, 1)
    assert part["complete"] == 1 and part["passed_over"] == []
    assert other.name not in json.dumps(cases.record(job)["shards"])
    assert cases.comparable(job) == expected
    assert freeze.verify(job)["status"] == "verified"


def test_a_library_of_a_share_that_opens_a_file_of_the_job_is_refused_it_and_says_so(tmp_path, run):
    """A library of a share opens a file where the job would be. Its guard refuses it. The
    library's audit lists that very path among what it refused and is not library-free,
    and its record says so too. The merged job is the job of a build on one host whose
    library opened a file it may not, with every library withdrawn for the file-read audit,
    none published and no freeze."""
    alone, job = tmp_path / "alone" / "job", tmp_path / "shared" / "job"
    earlier = alone.parent / "earlier-job" / "library.yaml"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("a: 1\n")
    status = run.built(_build(alone), steer={"opens": {"a NN": str(earlier)}})
    wanted = str(job / "a" / "library.yaml")
    for share in (2, 1):
        run.built(_share(job, share, 2), steer={"opens": {"a NN": wanted}})
    (attempt,) = [
        found
        for found in (_attempt(job, 1, 2), _attempt(job, 2, 2))
        if "a NN" in cases.built(found)
    ]
    document = json.loads(_one(attempt, "a_NN.json").read_text())
    assert [found["path"] for found in document["violations"]] == [wanted]
    assert document["clean"] is False and not job.exists()
    merge = run.start(_merge(job, 2))
    merged = run.finish(merge)
    if merged == REFUSED:
        assert not job.exists()
        pytest.fail(cases.said(merge.log))

    def answer(found):
        record = cases.record(found)
        rows = sorted(
            (
                row["type"],
                row["layout"],
                row["outcome"],
                row["logic_file"],
                row["file_read_audit_clean"],
            )
            for row in record["libraries"]
        )
        return record["verdict"], record["file_read_audit"]["all_clean"], rows

    verdict, clean, rows = answer(job)
    assert answer(alone) == (verdict, clean, rows)
    assert (
        verdict == {"status": "failed", "reasons": ["no logic file was written"]} and clean is False
    )
    assert ("a", "NN", "withdrawn: file-read audit missing or failed", None, False) in rows
    assert all(row[3] is None for row in rows) and merged == status == 1
