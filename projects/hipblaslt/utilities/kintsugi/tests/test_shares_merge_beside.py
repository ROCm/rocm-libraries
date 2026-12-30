# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The merge of a job's shares with check processes beside its check is the merge without.

Where a build states check processes (``coverage.checking``, as the driver's command line
does), a check process writes each record of a share down again and hashes it, from the
bytes the merge read, handed out without the digests the record states
(``shares._unstated``, ``shares._recorded``). The merge reads, hashes and decodes every file
itself, takes every record in the order of a merge without check processes, compares,
decides, and copies every file itself. The job, the refusals and their order are the ones of
a merge that does everything itself.
"""

import codecs
import concurrent.futures
import hashlib
import itertools
import json
import multiprocessing
import re
import shutil
import sys
from pathlib import Path

import pytest
from kintsugi.advisor import jobs
from kintsugi.advisor.zeroshot import (
    budget,
    coverage,
    driver,
    freeze,
    guard,
    names,
    provenance,
    shares,
)

from . import parallel_harness as harness
from . import zeroshot_fakes as fakes
from .test_shares_merge import (  # noqa: F401 - no_coverage_cache is a fixture of every test
    GUARDED,
    LABELS,
    _comparable,
    _host,
    _in,
    _outcome,
    _record,
    _share,
    _staged,
    _worker,
    no_coverage_cache,
)

# Check processes are started only where a pool of them can be (``coverage.poolable``); the
# merge is the plain one elsewhere, and what a test says of real processes is skipped.
pooled = pytest.mark.skipif(
    not coverage.poolable(),
    reason="no check process is started here (an older Python, small pipes, or a long path)",
)


@pytest.fixture(autouse=True)
def nothing_left_behind():
    """Every test ends without a live check process and with nothing stated on its thread."""
    yield
    assert multiprocessing.active_children() == []
    assert not coverage.stated() and not getattr(coverage._STATED, "running", False)


@pytest.fixture
def stub(monkeypatch):
    """The stub generator over LABELS in real library processes, on a host of 8 CPUs; a
    merge of these twelve small libraries asks for its check processes at once."""
    harness.install(monkeypatch, LABELS)
    monkeypatch.setattr(driver, "_worker", _worker)
    _host(monkeypatch)
    fakes.machine(monkeypatch)
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)


@pytest.fixture
def taken(monkeypatch):
    """``[the record's library, what a check process made of the record]`` of every record
    the check of a merge took, in the order it took them."""
    found, real = [], coverage._Window.next

    def watched(self):
        state, made = real(self)
        if self.parse is shares._recorded:
            found.append([state, made])
        return state, made

    monkeypatch.setattr(coverage._Window, "next", watched)
    return found


@pytest.fixture
def handed(monkeypatch):
    """``[the record's library, the bytes a check process was handed of the record]`` of
    every record the check of a merge handed to a check process, in the order it read them."""
    found, real = [], coverage._Window.add

    def watched(self, state, data=None):
        real(self, state, data)
        if self.parse is shares._recorded and self.items[-1][1] is not None:
            found.append([state, data])

    monkeypatch.setattr(coverage._Window, "add", watched)
    return found


@pytest.fixture
def pools(monkeypatch):
    """The number of processes of every pool of check processes that is made."""
    found, real = [], concurrent.futures.ProcessPoolExecutor

    class Counted(real):
        def __init__(self, max_workers=None, **options):
            found.append(max_workers)
            super().__init__(max_workers=max_workers, **options)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Counted)
    return found


def _merged(job, of, workers, merge=None, **request):
    """The merge of ``job`` as the driver's command line makes it, on ``workers`` slots
    with check processes stated (none with one slot). ``merge`` is the test's own merge."""
    with coverage.beside():
        return driver.build_all(
            harness.ARCH,
            job,
            workers=workers,
            progress=lambda _: None,
            attestation=lambda: dict(GUARDED),
            shares=merge or shares.Merge(job, of),
            **request,
        )


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _tree(part):
    """``{name in the job: sha256}`` of every file of the tree of a share."""
    return {
        path.relative_to(part.tree).as_posix(): _digest(path.read_bytes())
        for path in sorted(part.tree.rglob("*"))
        if path.is_file()
    }


def _held(job, names):
    """``{name: sha256}`` of the files ``names`` as the job holds them (None where it has none)."""
    return {
        name: _digest((job / name).read_bytes()) if (job / name).is_file() else None
        for name in names
    }


def _refusal(job, of, workers):
    """What a merge that must be refused says; it has created nothing."""
    with pytest.raises(shares.ShareError) as refused:
        _merged(job, of, workers)
    assert not job.exists()
    return str(refused.value)


def _record_file(part, row):
    """``(name in the job, sha256)`` of the record file that the record of a library of a
    share's outcome states its library wrote."""
    written = _record(part, row)["written"]
    (name,) = (name for name in written if "/record_" in name)
    return name, written[name]


def _written_down(record):
    """The bytes of the record file of a library whose worker returned ``record``
    (``driver._worker``). These are the statements the check of a merge writes a record down
    with, in a frame of their own, as ``shares._written`` is one."""
    text = {key: value for key, value in record.items() if key != "written"}
    return (json.dumps(text, indent=1, default=str) + "\n").encode()


def _bytes_of(record):
    """The bytes of ``record`` as a share writes it (``Share.finish``). What it states of
    the files its library wrote is its last member, as its worker returns it."""
    last = {key: value for key, value in record.items() if key != "written"}
    if "written" in record:
        last["written"] = record["written"]
    return json.dumps(coverage._encode(last), separators=(",", ":")).encode()


def _at(limit, call):
    """``call()`` with ``limit`` frames of recursion left below this one; None where that
    is not enough."""
    before = sys.getrecursionlimit()
    sys.setrecursionlimit(coverage._depth() + limit)
    try:
        return call()
    except RecursionError:
        return None
    finally:
        sys.setrecursionlimit(before)


def _least(call, low=60, high=600):
    """The fewest frames of recursion below this one with which ``call()`` is true. With
    one fewer it is not, or raises RecursionError."""
    assert not _at(low, call) and _at(high, call)
    while high - low > 1:
        middle = (low + high) // 2
        if _at(middle, call):
            high = middle
        else:
            low = middle
    return high


# --- the job ------------------------------------------------------------------------------------


@pooled
def test_a_merge_is_the_same_job_on_one_slot_and_with_check_processes(
    tmp_path, stub, taken, pools, handed
):
    single = harness.build(tmp_path / "single" / "job", 12)
    job = tmp_path / "merged" / "job"
    parts = [_share(job, share, 2)[0] for share in (1, 2)]
    trees = {name: sha256 for part in parts for name, sha256 in _tree(part).items()}
    # Per library, the digest its record states for its record file, and the bytes of the
    # record as its share holds them.
    stated, held = {}, {}
    for part in parts:
        for row in _outcome(part)["libraries"]:
            stated[row["task"]] = _record_file(part, row)[1]
            held[row["task"]] = (part.root / row["record"]).read_bytes()
    assert len(set(stated.values())) == 12
    found = {}
    for workers in (1, 2, 6):
        del taken[:], pools[:], handed[:]
        result = _merged(job, 2, workers)
        assert freeze.verify(job)["status"] == "verified"
        found[workers] = (
            _comparable(result),
            _held(job, trees),
            result["shards"],
            list(taken),
            list(pools),
            list(handed),
        )
        # The job record the merge wrote says of its shares what the merge returned.
        assert json.loads((job / freeze.JOB).read_text())["shards"] == result["shards"]
        # A job is made once, so this one is moved out of the way of the next merge.
        job.rename(tmp_path / "merged" / f"on-{workers}")
    # The job of one host, whatever wrote the records down; every file of the shares' trees
    # is in the job with the bytes its share holds; and the job says the same of its shares
    # (the attempts taken, their digests, how many were complete).
    for workers in found:
        assert found[workers][0] == _comparable(single), workers
        assert found[workers][1] == trees, workers
        assert found[workers][2] == found[1][2], workers
        # Every record of both shares was taken once, each share's in plan order.
        numbers = [number for number, _ in found[workers][3]]
        assert sorted(numbers) == list(range(12)), workers
        assert numbers == [number for number, _ in found[1][3]], workers
    # One slot states no check process, so the merge made every digest itself.
    assert all(not made for _, made in found[1][3]) and found[1][4] == [] and found[1][5] == []
    for workers in (2, 6):
        items, sizes, given = found[workers][3:]
        # The record of every library of both shares was written down by a check process.
        # what it made is the digest that library's record states for its record file, and
        # for no other file.
        assert [made for _, made in items] == [(stated[number],) for number, _ in items], workers
        # Each was handed to a check process without what it states of its files. The
        # digest that process was asked for, which the share's own bytes hold, is not in
        # what it was handed.
        assert sorted(number for number, _ in given) == list(range(12)), workers
        for number, data in given:
            assert stated[number].encode() in held[number]
            assert stated[number].encode() not in data and data.endswith(b',"written":{}}')
        # Never more check processes than the build has slots.
        assert sizes and max(sizes) <= workers, sizes


# --- the check ----------------------------------------------------------------------------------


@pooled
def test_the_first_refusal_of_the_check_is_the_one_of_a_merge_without_check_processes(
    tmp_path, stub, taken, pools
):
    """What a share holds is not what its outcome and its plan state. The cases are two
    files; one record that is not the record file its library wrote; two records of other
    libraries; a record of another library and, after it, one that is no JSON; and the
    reverse. With and without check processes the merge names the same one, the first in
    the order of the check, and creates nothing."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    path = part.root / shares.OUTCOME
    kept = path.read_bytes()
    rows = [row for row in json.loads(kept)["libraries"] if _record(part, row).get("logic_file")]
    originals = {index: (part.root / rows[index]["record"]).read_bytes() for index in (0, 1)}
    early, late = rows[0]["task"], rows[1]["task"]
    assert early < late

    def both():
        said = {workers: _refusal(job, 1, workers) for workers in (1, 8)}
        assert said[1] == said[8]
        return said[1]

    def rewritten(changes):
        """The records of ``rows`` replaced (``{row index: a change of the record, or the
        bytes in its place}``), each listed in the outcome with the digest of what it holds
        after that."""
        outcome = json.loads(kept)
        for index, change in changes.items():
            data = change
            if callable(change):
                record = coverage._decode(json.loads(originals[index]))
                change(record)
                data = _bytes_of(record)
            (part.root / rows[index]["record"]).write_bytes(data)
            outcome["files"][rows[index]["record"]]["sha256"] = _digest(data)
        path.write_text(json.dumps(outcome))

    def made_for(number):
        """What check processes made of the record of library ``number``, merge by merge."""
        return [made for state, made in taken if state == number]

    # Two files of two libraries with other bytes. The first by its name is the one refused.
    files = [Path(_record(part, row)["logic_file"]).relative_to(job).as_posix() for row in rows[:2]]
    bytes_of = {name: (part.tree / name).read_bytes() for name in files}
    for name, data in bytes_of.items():
        (part.tree / name).write_bytes(data + b"# other\n")
    first = min(_in(part, name) for name in files)
    assert f"{first} is not the bytes its outcome states" in both()
    for name, data in bytes_of.items():
        (part.tree / name).write_bytes(data)
    # A record that says one thing more than the record file its library wrote. Only the
    # digest of what it is written down as tells. A check process made that digest, of the
    # bytes it was handed and not the one the record states, and the merge refuses the
    # record on its own.
    del taken[:], pools[:]
    rewritten({1: lambda record: record.update(more="said")})
    assert "its record is not the record file it wrote" in both()
    changed = coverage._decode(json.loads((part.root / rows[1]["record"]).read_bytes()))
    assert pools and made_for(late)[-1] == (_digest(_written_down(changed)),)
    assert made_for(late)[-1] != (_record_file(part, rows[1])[1],)
    # Of two records of other libraries the earlier one in plan order is named.
    rewritten({0: lambda r: r.update(type="another"), 1: lambda r: r.update(layout="another")})
    assert f"its record of library {early} is of another library" in both()
    # The earlier record is of another library and the later one is no JSON. The later
    # one was read first (it is no record, so nothing of it is handed out), and the merge
    # still names the earlier one.
    del taken[:]
    rewritten({0: lambda record: record.update(type="another"), 1: b"{no json"})
    said = both()
    assert f"its record of library {early} is of another library" in said
    assert "cannot be read" not in said
    assert made_for(early)[-1] and made_for(late) == []  # the later one was never judged
    # In the reverse case the earlier one cannot be read, and is the one named.
    rewritten({0: b"{no json", 1: lambda record: record.update(layout="another")})
    said = both()
    assert f"the record of its library {early} cannot be read" in said
    assert "another library" not in said
    for index, data in originals.items():
        (part.root / rows[index]["record"]).write_bytes(data)
    path.write_bytes(kept)
    assert freeze.verify(Path(_merged(job, 1, 8)["out_dir"]))["status"] == "verified"


def test_what_a_check_process_does_not_answer_or_answers_wrongly_is_made_by_the_merge(
    tmp_path, stub, monkeypatch
):
    """Of every three records, what a check process made of one is lost and of one is
    another digest (wherever check processes run; elsewhere each has none or another
    one). The merge writes those records down itself, so the job is the job of one host,
    and a record that is not its record file is refused all the same."""
    single = harness.build(tmp_path / "single" / "job", 12)
    job = tmp_path / "merged" / "job"
    part, _ = _share(job, 1, 1)
    tree, take, count = _tree(part), coverage._Window.next, itertools.count()
    how = [None]  # per record, 0 lost, 1 another digest, 2 as made; None takes them in turn

    def spoiled(self):
        state, made = take(self)
        if self.parse is not shares._recorded:
            return state, made
        turn = next(count) % 3 if how[0] is None else how[0]
        return state, ((), ("0" * 64,), made)[turn]

    monkeypatch.setattr(coverage._Window, "next", spoiled)
    result = _merged(job, 1, 8)
    assert next(count) == 12  # every record of the share was taken once
    assert _comparable(result) == _comparable(single)
    assert _held(job, tree) == tree and freeze.verify(job)["status"] == "verified"
    job.rename(tmp_path / "merged" / "whole")
    # A record that says more than its record file, whatever is made of it beside the check.
    path = part.root / shares.OUTCOME
    outcome = json.loads(path.read_bytes())
    row = [row for row in outcome["libraries"] if _record(part, row).get("logic_file")][0]
    record = coverage._decode(json.loads((part.root / row["record"]).read_bytes()))
    data = _bytes_of(dict(record, more="said"))
    (part.root / row["record"]).write_bytes(data)
    outcome["files"][row["record"]]["sha256"] = _digest(data)
    path.write_text(json.dumps(outcome))
    for turn in (0, 1, 2):
        how[0] = turn
        assert "its record is not the record file it wrote" in _refusal(job, 1, 8)


def test_writing_a_record_down_again_opens_no_file(tmp_path, stub):
    """What a check process is asked for (``shares._recorded``), made here under a guard.
    It is the digest its library's record states for its record file, of the record's bytes
    alone. The guard has no file event to check (an open, a listing, a copy, a rename).
    Bytes that are no record give None, the same way; and so do the bytes of a record in
    another encoding than UTF-8 alone, which the check itself reads in the record's turn,
    so no codec is loaded for them."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    rows = [row for row in _outcome(part)["libraries"] if _record(part, row).get("written")]
    assert rows
    keyed = {"__items__": [[{"__tuple__": [1, 2]}, "a key that no record file can hold"]]}
    plain = (part.root / rows[0]["record"]).read_bytes()
    encoded = [
        codecs.BOM_UTF8 + plain,
        *(plain.decode().encode(name) for name in ("utf-16", "utf-16-le", "utf-32", "utf-32-be")),
    ]
    assert all(json.loads(data) == json.loads(plain) for data in encoded)  # a merge reads each
    for data, stated in [
        *(((part.root / row["record"]).read_bytes(), _record_file(part, row)[1]) for row in rows),
        (b"{no json", None),
        (json.dumps(keyed).encode(), None),
        *((data, None) for data in encoded),
    ]:
        with guard.LibraryFree() as active:
            made = shares._recorded(data)
        assert made == stated
        assert (active.events, active.accessed, active.violations) == (0, {}, [])


def test_a_record_is_handed_out_without_the_digests_it_states_or_not_at_all(tmp_path, stub):
    """What a check process is handed of a record (``shares._unstated``) is the record as its
    share holds it with what it states of its files left empty, so the digest of its record
    file is not in it; a check process makes that digest of it all the same. Bytes that end
    in any other way than a share writes a record are not handed out."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    rows = _outcome(part)["libraries"]
    assert len(rows) == 12
    for row in rows:
        data, stated = (part.root / row["record"]).read_bytes(), _record_file(part, row)[1]
        whole = json.loads(data)
        cut = shares._unstated(data)
        assert json.loads(cut) == dict(whole, written={}) and list(json.loads(cut)) == list(whole)
        assert stated.encode() in data and stated.encode() not in cut
        assert shares._recorded(cut) == stated
        # The same record, or one that says more, written in another way.
        for other in (
            data + b"\n",
            json.dumps(whole).encode(),
            json.dumps(whole, indent=1).encode(),
            json.dumps(dict(whole, more="said"), separators=(",", ":")).encode(),
            json.dumps({"written": whole["written"], **whole}, separators=(",", ":")).encode(),
        ):
            assert json.loads(other)["written"] == whole["written"]
            assert shares._unstated(other) is None
    # What states something else than the sha256 of each file, and what is no record.
    for written in ({"a/record_NN.json": None}, {"a/record_NN.json": "0" * 63}, ["0" * 64]):
        data = json.dumps({"type": "a", "written": written}, separators=(",", ":")).encode()
        assert shares._unstated(data) is None
    for data in (b"", b"{no json", b"[1,2]", b'{"type":"a"}'):
        assert shares._unstated(data) is None


@pooled
def test_a_record_that_does_not_end_as_a_share_writes_it_is_written_down_by_the_merge(
    tmp_path, stub, taken, handed
):
    """One record of a share is the same record written with other separators, and its
    outcome lists the bytes it holds. Nothing of it is handed to a check process. The
    merge writes it down itself, as a merge without check processes does, and the job is
    the job of one host."""
    single = harness.build(tmp_path / "single" / "job", 12)
    job = tmp_path / "merged" / "job"
    part, _ = _share(job, 1, 1)
    tree, path = _tree(part), part.root / shares.OUTCOME
    outcome = json.loads(path.read_bytes())
    row = [row for row in outcome["libraries"] if _record(part, row).get("logic_file")][0]
    data = json.dumps(json.loads((part.root / row["record"]).read_bytes())).encode()
    (part.root / row["record"]).write_bytes(data)
    outcome["files"][row["record"]]["sha256"] = _digest(data)
    path.write_text(json.dumps(outcome))
    result = _merged(job, 1, 8)
    assert _comparable(result) == _comparable(single)
    assert _held(job, tree) == tree and freeze.verify(job)["status"] == "verified"
    # Every other record went to a check process, which made its digest.
    others = sorted(set(range(12)) - {row["task"]})
    assert sorted(number for number, _ in handed) == others
    assert sorted(number for number, made in taken if made) == others and len(taken) == 12


@pooled
def test_a_check_process_loads_no_codec_for_the_bytes_of_a_record(tmp_path, stub):
    """The bytes of one record as a share holds them, and in four other encodings a merge
    reads too, handed to new check processes under a session's guard. A check process
    makes the digest of the first and nothing of the others, and what its guard checked
    holds no file of a codec. A merge alone decodes such a record in the record's turn,
    in its own process, and never the record of an attempt it gave up before that."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    row = [row for row in _outcome(part)["libraries"] if _record(part, row).get("logic_file")][0]
    plain, stated = (part.root / row["record"]).read_bytes(), _record_file(part, row)[1]
    encoded = [
        codecs.BOM_UTF8 + plain,
        *(plain.decode().encode(name) for name in ("utf-16", "utf-16-le", "utf-32-be")),
    ]
    assert all(json.loads(data) == json.loads(plain) for data in encoded)  # a merge reads each
    items, made = [plain, *encoded, plain], []
    with fakes.session(tmp_path) as active:
        with coverage.beside(), coverage.checking(2):
            with coverage.window(shares._recorded, len(items)) as ahead:
                for data in items:
                    ahead.reading(len(data))
                    ahead.add(None, data)
                    while ahead.full():
                        made.append(ahead.next()[1])
                while ahead:
                    made.append(ahead.next()[1])
    assert made == [(stated,), (None,), (None,), (None,), (None,), (stated,)]
    children = list(active.children.values())
    assert children and all(child["complete"] and not child["violations"] for child in children)
    checked = {path for paths in ahead.counted.values() for path in paths}
    codec = ("utf_8_sig", "utf_16", "utf_32")  # the modules that decode the other four
    assert [path for path in sorted(checked) if Path(path).name.startswith(codec)] == []
    assert active.violations == []


def test_a_claim_that_fails_leaves_the_check_to_the_merge_and_a_cancelled_one_ends_it(
    tmp_path, stub, monkeypatch, taken, pools
):
    """The check asks the build's budget for the slots of its check processes, once. A
    budget that gives none leaves the check as it is without check processes. The merge
    writes every record down itself and makes the job of one host; no attempt is passed
    over for it and no share is named to be built again. A job that is cancelled as the
    merge asks for its slots is cancelled, and nothing is created."""
    single = harness.build(tmp_path / "single" / "job", 12)
    job = tmp_path / "merged" / "job"
    part, _ = _share(job, 1, 1)
    tree = _tree(part)
    poolable, slots, make = coverage.poolable, budget.Budget.slots, shares.Merge.make
    asked, checked = [], []

    def no_slot(self, wanted=None, cancelled=None):
        asked.append(wanted)
        if len(asked) == 1:  # the claim of the check; what follows it is given its slots
            raise OSError("no slot")
        return slots(self, wanted, cancelled)

    def claimed(self, wanted=None, cancelled=None):
        asked.append(wanted)
        return slots(self, wanted, cancelled)

    def after_the_check(self):
        """What the check asked of the budget and said, the digests it had of check
        processes, and the pools it started. What follows it asks as this host allows."""
        checked.append(
            (list(asked), list(self.notes), [bool(made) for _, made in taken], list(pools))
        )
        monkeypatch.setattr(coverage, "poolable", poolable)
        return make(self)

    monkeypatch.setattr(coverage, "poolable", lambda: True)  # the claim is made on any host
    monkeypatch.setattr(budget.Budget, "slots", no_slot)
    monkeypatch.setattr(shares.Merge, "make", after_the_check)
    result = _merged(job, 1, 8)
    # One claim, of no more slots than the build has. No attempt was passed over for it,
    # no check process was started, and the merge wrote all twelve records down itself.
    ((claims, notes, digests, started),) = checked
    assert len(claims) == 1 and 2 <= claims[0] <= 8
    assert notes == [] and started == [] and digests == [False] * 12
    assert _comparable(result) == _comparable(single)
    assert _held(job, tree) == tree and freeze.verify(job)["status"] == "verified"
    job.rename(tmp_path / "merged" / "without-a-slot")
    monkeypatch.setattr(shares.Merge, "make", make)
    # The build hands the claim its own flag. Cancelled as the merge asks, it ends there.
    del asked[:]
    monkeypatch.setattr(coverage, "poolable", lambda: True)
    monkeypatch.setattr(budget.Budget, "slots", claimed)
    merge = shares.Merge(job, 1)
    with pytest.raises(jobs.Cancelled):
        _merged(job, 1, 8, merge=merge, cancelled=lambda: bool(asked))
    assert len(asked) == 1 and merge.notes == [] and merge._taken is None and not job.exists()
    # Neither left anything in the way, so with slots to have, the share is merged.
    monkeypatch.setattr(budget.Budget, "slots", slots)
    monkeypatch.setattr(coverage, "poolable", poolable)
    assert freeze.verify(Path(_merged(job, 1, 8)["out_dir"]))["status"] == "verified"


def test_a_claim_that_fails_at_a_later_share_leaves_the_refusal_of_an_earlier_one(
    tmp_path, stub, monkeypatch, taken
):
    """Two shares. The last library of the first has the record of another library, and
    the budget gives the check no slot when it asks, which is while it checks the second
    share. The merge names the first share to be built again, with the reason, in the
    words of a merge on one slot, and creates nothing."""
    job = tmp_path / "job"
    parts = [_share(job, share, 2)[0] for share in (1, 2)]
    path = parts[0].root / shares.OUTCOME
    outcome = json.loads(path.read_bytes())
    row = outcome["libraries"][-1]
    data = _bytes_of(dict(_record(parts[0], row), type="another"))
    (parts[0].root / row["record"]).write_bytes(data)
    outcome["files"][row["record"]]["sha256"] = _digest(data)
    path.write_text(json.dumps(outcome))
    # The check asks for its slots once it has read one byte more than the records of the
    # first share hold.
    records = [(parts[0].root / library["record"]).read_bytes() for library in outcome["libraries"]]
    monkeypatch.setattr(coverage, "POOLED_BYTES", sum(map(len, records)) + 1)
    monkeypatch.setattr(coverage, "poolable", lambda: True)  # the claim is made on any host
    asked = []

    def no_slot(self, wanted=None, cancelled=None):
        asked.append([number for number, _ in taken])  # the records judged by then
        raise OSError("no slot")

    monkeypatch.setattr(budget.Budget, "slots", no_slot)
    said = {}
    for workers in (1, 8):
        del taken[:]
        said[workers] = _refusal(job, 2, workers)
    assert said[8] == said[1]
    words = rf"build again share 1 \([0-9a-f]{{16}}: its record of library {row['task']} is "
    assert re.search(words + r"of another library\) of 2$", said[1])
    # The one claim, of the merge on 8 slots, came when every record of the first share had
    # been judged. The refusal of that share was there, and is the one the merge gives.
    assert asked == [[library["task"] for library in outcome["libraries"]]]


def test_the_check_takes_a_record_as_deep_as_its_own_statements_allow(
    tmp_path, stub, monkeypatch, pools
):
    """A whole share with a record that holds 120 lists in each other. The check takes it
    with exactly the frames of recursion its statements need where a merge without check
    processes has them. That is the decoding of a record below ``check`` and ``_attempt``,
    and its writing down below one more (``_written``); with one frame fewer the attempt is
    passed over. With check processes stated the depth is the same, and one with less room
    than the check leaves the record to it."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    path = part.root / shares.OUTCOME
    outcome = json.loads(path.read_bytes())
    row = [row for row in outcome["libraries"] if _record(part, row).get("logic_file")][0]
    record, name = _record(part, row), _record_file(part, row)[0]
    record["nested"] = []
    for _ in range(120):
        record["nested"] = [record["nested"]]
    # The record file says the same, and the record and the outcome state what each holds.
    file = _written_down(record)
    (part.tree / name).write_bytes(file)
    record["written"][name] = outcome["files"][_in(part, name)]["sha256"] = _digest(file)
    data = _bytes_of(record)
    (part.root / row["record"]).write_bytes(data)
    outcome["files"][row["record"]]["sha256"] = _digest(data)
    path.write_text(json.dumps(outcome))

    def stop(self):
        raise shares.ShareError("checked: this test goes no further")

    merge = shares.Merge(job, 1)
    with monkeypatch.context() as patched:  # the build's plan, and the check at full depth
        patched.setattr(shares.Merge, "make", stop)
        with pytest.raises(shares.ShareError, match="this test goes no further"):
            _merged(job, 1, 1, merge=merge)
    assert merge._taken and not job.exists()
    text = json.loads(data, object_pairs_hook=shares._object)
    decoded = names.current("library", coverage._decode(text))

    def checked():
        try:
            merge.check()
        except shares.ShareError:  # the attempt was passed over, and the share has no other
            return False
        return True

    least = {
        "decode": _least(lambda: coverage._decode(text) is not None),
        "write": _least(lambda: bool(_written_down(decoded))),
        "check": _least(checked),
    }
    assert least["check"] == max(least["decode"], least["write"]) + 2, least
    if not coverage.poolable():
        return

    def beside(limit):
        del pools[:]
        with coverage.beside(), coverage.checking(2):
            return _at(limit, checked), list(pools)

    assert beside(least["check"]) == (True, [2])
    assert beside(least["check"] - 1) == (False, [2])


# --- the copy -----------------------------------------------------------------------------------


@pooled
def test_a_share_that_changes_under_a_merge_with_check_processes_ends_it(
    tmp_path, stub, taken, monkeypatch
):
    """Checked whole with check processes beside the check, then two libraries change
    before they are copied. The merge ends on the file of the first of them in plan order,
    with the words of a merge on one slot, and has copied the same files. What it made
    is no job, and holds neither changed file."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    tree, libraries = _tree(part), _outcome(part)["libraries"]
    rows = [row for row in libraries if _record(part, row).get("logic_file")]
    # The second and the third library that have a logic file, so one is copied before them.
    logic = [
        Path(_record(part, row)["logic_file"]).relative_to(job).as_posix() for row in rows[1:3]
    ]
    kept, make = [(part.tree / name).read_bytes() for name in logic], shares.Merge.make
    before = [row for row in libraries if row["task"] < rows[1]["task"]]
    assert rows[0] in before and rows[1]["task"] < rows[2]["task"]

    def changed(self):
        make(self)
        for name, data in zip(logic, kept):
            (part.tree / name).write_bytes(data + b"# later\n")

    said, left = {}, {}
    for workers in (8, 1):
        monkeypatch.setattr(shares.Merge, "make", changed)
        del taken[:]
        match = f"{re.escape(logic[0])} of share 1 changed while the job was merged: remove"
        with pytest.raises(shares.ShareError, match=match) as refused:
            _merged(job, 1, workers)
        said[workers], left[workers] = str(refused.value), _held(job, tree)
        # What it made is taken for a job by nothing. It has no job record and is not
        # frozen, neither changed file is in it, and neither a merge nor a share goes on.
        assert job.is_dir() and not (job / "zero-shot-job.json").exists()
        assert not (job / logic[0]).exists() and not (job / logic[1]).exists()
        assert freeze.verify(job)["status"] == "not frozen"
        with pytest.raises(shares.ShareError, match="exists"):
            shares.Share(job, 1, 1).reserve()
        # Every library before the refused one is in the job, with the bytes its record states.
        for row in before:
            written = _record(part, row).get("written") or {}
            assert _held(job, written) == written
        # The check had its digests of check processes exactly where the build has slots.
        assert len(taken) == 12 and all(bool(made) == (workers > 1) for _, made in taken)
        monkeypatch.setattr(shares.Merge, "make", make)
        for name, data in zip(logic, kept):
            (part.tree / name).write_bytes(data)
        with pytest.raises(shares.ShareError, match="exists: a job is made once"):
            _merged(job, 1, workers)
        shutil.rmtree(job)
    # The same words, and file for file the same part of a job, because the merge copies in
    # plan order, by itself, and nothing after the file it ends on.
    assert said[8] == said[1] and left[8] == left[1]
    assert any(left[8].values()) and not all(left[8].values())
    assert freeze.verify(Path(_merged(job, 1, 8)["out_dir"]))["status"] == "verified"


# --- the session's audit ------------------------------------------------------------------------


@pooled
def test_the_session_audit_of_a_merge_with_check_processes_holds_the_paths_of_one_without(
    tmp_path, monkeypatch
):
    """The driver's own command merges the same shares with check processes and then on
    one slot. Each check process is listed in the session's audit, complete and without a
    refusal; the ones of the merge's check are among them, by their process ids, and each
    was handed the rules of the session's guard for its own. The two audits hold the same
    paths of the job and of its shares, and the one with check processes every path of
    the other."""
    fakes.install(monkeypatch, labels=("a", "b"))
    fakes.machine(monkeypatch)
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    monkeypatch.setattr(coverage, "POOLED_BYTES", 0)
    _host(monkeypatch)
    out = tmp_path / "jobs" / "job"
    common = ["--arch", harness.ARCH, "--out", str(out)]
    for share in ("1/2", "2/2"):
        assert driver.main([*common, "--share", share]) == 0
    # The check processes of the merge's check, by their process ids, and the rules each
    # parse of a record was handed for its guard.
    mine, rules = set(), []
    note, submit = coverage._Window.note, coverage._Window.submit

    def noted(self, pool):
        note(self, pool)
        if self.parse is shares._recorded:
            mine.update(self.started)

    def submitted(self, asked, function, *given):
        if function is coverage._answer and given[1] is shares._recorded:
            rules.append(given[0])
        return submit(self, asked, function, *given)

    monkeypatch.setattr(coverage._Window, "note", noted)
    monkeypatch.setattr(coverage._Window, "submit", submitted)
    audits, libraries = [], []
    for workers in ("6", "1"):
        assert driver.main([*common, "--merge-shares", "2", "--workers", workers]) == 0
        assert freeze.verify(out)["status"] == "verified"
        audits.append(json.loads((out / "library-free-audit.json").read_text()))
        libraries.append(
            {
                path.relative_to(out).as_posix(): _digest(path.read_bytes())
                for path in out.glob("*/*")
                if path.is_file()
            }
        )
        out.rename(tmp_path / f"on-{workers}")
    beside, alone = audits
    assert libraries[0] == libraries[1] and libraries[0]
    assert beside["violations"] == alone["violations"] == []
    assert beside["clean"] is alone["clean"] is True
    assert "child_processes" not in alone
    children = beside["child_processes"]
    assert children and all(child["complete"] and not child["violations"] for child in children)
    # The ones that wrote the records down are among them, and the rules they were handed
    # are the ones the session's audit states of its own guard.
    listed = {child["pid"]: child for child in children}
    assert mine and mine <= set(listed)
    assert all(listed[pid]["complete"] and not listed[pid]["violations"] for pid in mine)
    assert rules and all(
        [list(given[0]), list(given[1])] == [beside["denied_roots"], beside["allowed_roots"]]
        for given in rules
    )
    # What a check process's guard checked is in the session's audit (a new process loads
    # the modules that tell its parser under its guard; a record is written down again
    # without a file, see above). None of it is a path of the job or of its shares. The
    # session holds the ones a merge on one slot holds, and no other.
    here = [{path for path in audit["paths"] if path.startswith(str(tmp_path))} for audit in audits]
    assert here[0] == here[1] and any(str(shares.home(out)) in path for path in here[0])
    # Nor does the merge on one slot open anything, anywhere, that the one with check
    # processes did not (it ran second, when what a first use loads is loaded).
    assert set(alone["paths"]) <= set(beside["paths"])
