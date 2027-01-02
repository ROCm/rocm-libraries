# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A type's forms probed in pieces, each in a probe process of its own.

The rows are those of one process per type for any worker count and any cut, also when a probe
process dies, and no more processes than ``workers`` run at once.

The kernel search of one form is answered from names and the probe processes run in this one.
The last two tests are the exception. One uses real probe processes that a cancel stops, the
other the real generator. CPU only.
"""

import concurrent.futures
import contextlib
import copy
import json
import os
import threading
import zlib
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import connection

import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import axes, coverage, discovery

from . import form_piece_cases as cases
from .advisor_cases import needs_generator
from .test_discovery import gone, until

ARCH = "gfxX"
REAL_ARCH = "gfx1201"
SCORER = {"available": True}
WORKERS = (1, 2, 3, 8, 128)
# Pairs of ``(coverage.WHOLE_PROBES, coverage.PIECE_PROBES)``. In order they are the module's
# own, every type cut by layout, layouts cut in three, every probe a piece, every type whole
# and long layouts cut in two.
CUTS = ((16, 150), (0, 150), (0, 3), (0, 1), (1000, 150), (16, 5))
PATIENCE = 20  # seconds a probe process waits for the others it should run beside
EVERY = coverage.LAYOUTS + coverage.CONJUGATE_LAYOUTS
BESIDE = "the rows beside the forms"  # in ``Pool.kills``, the probe of a type's unowned MX row
EACH = discovery.each  # the fixture replaces it; one test puts it back

FORMS = (
    axes.Form("OutputAmaxD", "amax", {"OutputAmaxD": True}),
    axes.Form("UseScaleCD", "scale", {"UseScaleCD": True}, via="a request"),
    axes.Form("GroupedGemm", "grouped", {"GroupedGemm": True}),
    axes.Form("SwizzleTensorA", "swizzle", {"SwizzleTensorA": True}),
    axes.Form("UseE", "epilogue", {"UseE": True}),
    axes.Form("Gradient", "gradient", {"Gradient": True}),
    axes.Form("DataTypeA=f16", "conversion", {"DataTypeA": "H"}, via="a compute mode"),
)
OWNED = axes.Form("MXBlockA=32", "mx", {"MXBlockA": 32})  # as an owner lists one, in TN only


def listed(label, layout):
    """``axes.forms`` of the test's types, the same forms in every layout and one more in TN.
    The type ``small`` has two forms."""
    return list(FORMS[:2]) if label == "small" else list(FORMS) + [OWNED] * (layout == "TN")


def verdict(arch, row, form, layout, instruction, fixed_kernel=False):
    """``coverage._variant`` answered from the names alone, as a real probe depends on nothing
    else. It gives every status, and kernel parameters for some layouts of a form only."""
    seed = zlib.crc32(f"{row['type']} {form.name} {layout}".encode())
    status = coverage.VARIANT_STATUSES[seed % 4]
    pins = {"DepthU": 8 << seed % 3} if seed % 5 < 2 else None
    return status, f"{arch} {row['type']} {form.name} {layout} {instruction} {fixed_kernel}", pins


def refused(mac_a, mac_b, compute, xdl=False):
    return {"a rule": 2, "another rule": 1} if mac_a in ("S", "F8") else {}


def matrix_row(name, key, layouts, served=None, instruction=(16, 16, 4, 1)):
    return {
        "type": name,
        "key": list(key),
        "ranked_by_origami": instruction is not None,
        "kernel_family": {"matrix_instruction": list(instruction) if instruction else None},
        "layouts": {
            layout: {"status": "served" if served is None or layout in served else "gap"}
            for layout in layouts
        },
    }


ROWS = [
    matrix_row("real", "SSSS", coverage.LAYOUTS),  # 29 probes, and the storage pairs refused
    matrix_row("small", "DDDD", ("NN",)),  # 2 probes
    matrix_row("complex", "CCCC", EVERY, instruction=None),  # 64 probes, MAC kernels
    matrix_row("nowhere", "ZZZZ", coverage.LAYOUTS, served=()),
    matrix_row("partly", "HHHS", coverage.LAYOUTS, served=("NT", "TN")),  # 15 probes
    # 15 probes, the storage pairs refused and, with no owner of the MX forms, an MX row
    matrix_row("mx", ("F8", "B8", "S", "S"), coverage.LAYOUTS, served=("TN", "TT")),
]
PROBES = {"real": 29, "small": 2, "complex": 64, "partly": 15, "mx": 15}
PIECES = {"real": 4, "small": 1, "complex": 9, "partly": 1, "mx": 1}  # with the module's cut


class Pool:
    """``discovery.each`` with the probe process in this one. It records what it was asked and
    how many processes it stood for at once, and a probe of ``kills`` ends its process."""

    def __init__(self):
        self.asked = []  # the call of each probe process, in the order they started
        self.kills = set()  # deadly probes, as (type, layout, form name) or (type, BESIDE)
        self.together = 0  # a probe process waits until this many run at once
        self.running = self.most = 0
        self.lock = threading.Condition()

    def deadly(self, call):
        _, row, forms, unowned_mx, _ = call
        mine = {(row["type"], layout, form.name) for layout, form in probes(forms)}
        return bool(mine & self.kills) or (unowned_mx and (row["type"], BESIDE) in self.kills)

    def each(self, workers, function, calls, setup=None, args=(), tick=None):
        assert function is coverage._variants_of and setup is discovery.adopt_preflight
        assert args == (ARCH, SCORER) and workers == 1 and len(calls) == 1  # a process each
        (call,) = calls
        with self.lock:
            self.asked.append(call)
            self.running += 1
            self.most = max(self.most, self.running)
            self.lock.notify_all()
            self.lock.wait_for(lambda: self.most >= self.together, PATIENCE)
        try:
            tick(0, 1)
            if self.deadly(call):
                raise coverage.ProbeDied("a discovery probe process died before answering")
            found = function(*call)
            tick(1, 1)
            return [found]
        finally:
            with self.lock:
                self.running -= 1


@pytest.fixture(params=["unowned", "owned"])
def faked(request, monkeypatch):
    """``coverage`` with the test's forms, the kernel search answered from names and the probe
    processes in this one. Returns the pool. With ``unowned`` no stage report owns the MX
    forms, so a type of MX inputs gets its one MX row beside the forms."""
    owners = {} if request.param == "unowned" else {"mx": lambda label, layout: []}
    monkeypatch.setattr(axes, "OWNERS", owners)
    monkeypatch.setattr(axes, "forms", listed)
    monkeypatch.setattr(axes, "api_refused", refused)
    monkeypatch.setattr(coverage, "_variant", verdict)
    monkeypatch.setattr(coverage, "_SCORER", {ARCH: SCORER})
    pool = Pool()
    monkeypatch.setattr(discovery, "each", pool.each)
    return pool


def cut_at(monkeypatch, cut):
    monkeypatch.setattr(coverage, "WHOLE_PROBES", cut[0])
    monkeypatch.setattr(coverage, "PIECE_PROBES", cut[1])


def unowned():
    return "mx" not in axes.OWNERS


def probes(forms):
    """``[(layout, form)]`` of ``forms``, in the order one process probes them."""
    return [(layout, form) for layout, found in forms.items() for form in found]


def typed(rows=ROWS):
    """``(row, forms)`` of the types with a served layout."""
    return [(row, forms) for row in rows for forms in [coverage._forms_of(row)] if forms]


def pieces_of(forms, workers):
    """The pieces ``variants`` probes ``forms`` in, which is the type whole with one worker."""
    return coverage._pieces(forms) if workers > 1 else [forms]


def whole_calls():
    """``{type: the call that probes the type whole}``."""
    return {row["type"]: (ARCH, row, forms, unowned(), True) for row, forms in typed()}


def one_process_per_type(rows=ROWS):
    """The rows of one process per type when no process dies, each type whole in one
    ``_variants_of`` call."""
    return [
        entry
        for row, forms in typed(rows)
        for entry in coverage._variants_of(ARCH, row, forms, unowned(), True)
    ]


def one_isolated_process_per_type(rows=ROWS):
    """The rows of one process per type whatever dies, each type whole in a probe process of
    its own, which is probed in halves if it dies."""
    return [
        entry
        for row, forms in typed(rows)
        for entry in coverage._isolated(ARCH, row, forms, unowned(), True)
    ]


def same(found, expected):
    """Whether two lists of form rows are equal as the cache and the job's records see them.
    That covers the entries, their order, the order of the keys inside every dict, and the
    digest."""

    def digest(rows):
        return coverage._payload_digest(coverage._encode(rows))

    return (
        found == expected
        and json.dumps(found) == json.dumps(expected)
        and digest(found) == digest(expected)
    )


def test_the_test_s_forms_have_every_shape_of_a_form_row(faked):
    """The equalities below compare every status, kernel parameters that start after a form's
    first layout, a form of one layout, and the rows beside the forms."""
    rows = one_process_per_type()
    statuses = set(coverage.VARIANT_STATUSES)
    assert {status for row in rows for status in row["layouts"].values()} == statuses
    assert {row["status"] for row in rows} == statuses
    assert any(row.get("via") for row in rows) and any("via" not in row for row in rows)
    pinned = [row for row in rows if "pins" in row]
    assert any(next(iter(row["pins"])) != next(iter(row["layouts"])) for row in pinned)
    assert any(set(row["pins"]) == set(row["layouts"]) for row in pinned)
    assert 0 < len(pinned) < len(rows)
    assert any(list(row["layouts"]) == ["TN"] and row["class"] == "mx" for row in rows)
    counted = [row for row in rows if "count" in row]
    assert [(row["type"], row["count"]) for row in counted] == [("real", 3), ("mx", 3)]
    unnamed = [row["variant"] for row in rows if "label" not in row and "count" not in row]
    assert unnamed == ["MXBlockA=32+MXBlockB=32"] * unowned()
    assert {len(row["layouts"]) for row in rows} == {1, 2, 4, 9}
    assert {row["type"]: len(probes(forms)) for row, forms in typed()} == PROBES
    # A dict with its keys in another order is equal, but not the same rows.
    moved = [dict(reversed(row.items())) for row in rows]
    assert moved == rows and not same(moved, rows) and same(copy.deepcopy(rows), rows)


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("label", sorted(PROBES))
def test_a_piece_is_a_layout_or_an_even_part_of_one(faked, monkeypatch, label, cut):
    cut_at(monkeypatch, cut)
    row = next(row for row in ROWS if row["type"] == label)
    forms = coverage._forms_of(row)
    pieces = coverage._pieces(forms)
    assert [probe for piece in pieces for probe in probes(piece)] == probes(forms)
    assert all(list(piece) == list(forms) for piece in pieces)  # every layout, in order
    if PROBES[label] <= cut[0]:
        assert len(pieces) == 1 and pieces[0] is forms  # a small type, as it was listed
        return
    for layout, found in forms.items():
        mine = [piece[layout] for piece in pieces if piece[layout]]
        sizes = [len(part) for part in mine]
        # Of one layout only, the fewest of at most the limit, of even size.
        assert all(
            probes(piece) == [(layout, f) for f in piece[layout]]
            for piece in pieces
            if piece[layout]
        )
        assert len(mine) == -(-len(found) // cut[1]) and max(sizes) <= cut[1]
        assert max(sizes) - min(sizes) <= 1
    if cut == CUTS[0]:
        assert len(pieces) == PIECES[label]


def test_a_layout_without_forms_has_no_piece():
    forms = {"NN": [], "NT": list(FORMS) * 3, "TN": []}
    pieces = coverage._pieces(forms)
    assert [list(piece) for piece in pieces] == [["NN", "NT", "TN"]]
    assert pieces[0] == forms and pieces[0] is not forms
    assert coverage._pieces({"NN": [], "TN": list(FORMS[:2])}) == [
        {"NN": [], "TN": list(FORMS[:2])}
    ]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("workers", WORKERS)
def test_the_rows_are_those_of_one_process_per_type(faked, monkeypatch, workers, cut):
    cut_at(monkeypatch, cut)
    names = [row["type"] for row, _ in typed()]
    queued = []  # the type of each piece, in the order the pieces were queued

    class Threads(concurrent.futures.ThreadPoolExecutor):
        def submit(self, function, *args):
            queued.append(args[1]["type"] if function is coverage._isolated else names[args[0]])
            return super().submit(function, *args)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Threads)
    expected = one_process_per_type()
    given = copy.deepcopy(ROWS)
    assert same(coverage.variants(ARCH, ROWS, workers), expected)
    assert ROWS == given  # the matrix rows are only read
    # One probe process per piece. A type that is one piece gets the call that probes it
    # whole, the pieces of the others come in order, and only the last carries the rows beside
    # the forms. With one worker every type is one piece.
    whole = whole_calls()
    calls = {}
    for call in faked.asked:
        calls.setdefault(call[1]["type"], []).append(call)
    assert set(calls) == set(PROBES)
    for name, mine in calls.items():
        pieces = pieces_of(whole[name][2], workers)
        assert all(call[1] is whole[name][1] for call in mine)  # the type's own matrix row
        if len(pieces) == 1:
            assert mine == [whole[name]]
            continue
        mine.sort(key=lambda call: pieces.index(call[2]))
        assert [call[2] for call in mine] == pieces
        beside = [(False, False)] * (len(pieces) - 1) + [(unowned(), True)]
        assert [call[3:] for call in mine] == beside
    # The queue holds every type's first piece, then every type's second, each in row order.
    seen, turns = {}, []
    for name in queued:
        seen[name] = seen.get(name, 0) + 1
        turns.append(seen[name])
    assert len(queued) == len(faked.asked) and turns == sorted(turns)
    assert [name for name, turn in zip(queued, turns) if turn == 1] == names


DEATHS = {
    "one probe": {("complex", "TN", "GroupedGemm")},
    "a type's first probe": {("real", "NN", "OutputAmaxD")},
    "the last probe of two types": {
        ("real", "TT", "DataTypeA=f16"),
        ("mx", "TT", "DataTypeA=f16"),
    },
    "a form in every layout": {("partly", layout, "UseScaleCD") for layout in ("NT", "TN")},
    "probes of every type": {
        ("real", "NT", "UseE"),
        ("small", "NN", "UseScaleCD"),
        ("complex", "NN", "OutputAmaxD"),
        ("complex", "CC", "DataTypeA=f16"),
        ("partly", "TN", "MXBlockA=32"),
        ("mx", "TN", "Gradient"),
    },
    "the rows beside the forms": {("mx", BESIDE), ("real", "TN", "SwizzleTensorA")},
}


def check_what_died(expected, alive, kills):
    """Assert that ``expected`` holds the forms of ``alive`` (the rows when nothing dies), with
    the probes ``kills`` unresolved because their process died and every other verdict, reason
    and kernel parameter unchanged."""
    dead = {(kill[0], kill[2], kill[1]) for kill in kills}
    rows = {(row["type"], row["variant"]): row for row in expected}
    assert len(rows) == len(expected) and set(rows) == {(r["type"], r["variant"]) for r in alive}
    for row in alive:
        mine = rows[(row["type"], row["variant"])]
        assert list(mine["layouts"]) == list(row["layouts"]) == list(mine["reasons"])
        for layout, status in row["layouts"].items():
            died = (row["type"], row["variant"], layout) in dead
            assert mine["layouts"][layout] == ("unresolved" if died else status)
            assert mine["reasons"][layout] == (coverage._DIED if died else row["reasons"][layout])
            pins = None if died else row.get("pins", {}).get(layout)
            assert mine.get("pins", {}).get(layout) == pins
        assert mine["status"] == next(
            s for s in coverage.VARIANT_STATUSES if s in mine["layouts"].values()
        )
    reasons = [reason for row in expected for reason in row["reasons"].values()]
    assert reasons.count(coverage._DIED) == len(dead)


@pytest.mark.parametrize("deaths", sorted(DEATHS))
def test_a_piece_whose_process_dies_has_its_type_probed_whole_as_before(faked, monkeypatch, deaths):
    """A form that kills its probe process every time gives the rows of one process per type,
    for any cut and worker count. The type is probed again whole, which halves it down to the
    form, and nothing its pieces answered is kept."""
    faked.kills = DEATHS[deaths]
    expected = one_isolated_process_per_type()
    if not any(kill[1:] == (BESIDE,) for kill in faked.kills):
        check_what_died(expected, one_process_per_type(), faked.kills)
    whole = whole_calls()
    dying = {name for name, call in whole.items() if faked.deadly(call)}
    for cut in CUTS:
        cut_at(monkeypatch, cut)
        for workers in WORKERS:
            faked.asked.clear()
            assert same(coverage.variants(ARCH, ROWS, workers), expected), (cut, workers)
            # The types probed whole are those that are one piece and those a piece of
            # which died, no other type, and each of them once.
            again = [call[1]["type"] for call in faked.asked if call == whole[call[1]["type"]]]
            alone = {name for name, call in whole.items() if len(pieces_of(call[2], workers)) == 1}
            assert sorted(again) == sorted(alone | dying), (cut, workers)


def test_after_a_death_the_rows_beside_the_forms_follow_the_first_half(faked, monkeypatch):
    """The rows of a type whose process died, written out. The halves are probed apart and the
    first carries the rows beside the forms."""
    monkeypatch.setattr(axes, "api_refused", lambda *_: {"a rule": 2})
    row = next(row for row in ROWS if row["type"] == "small")
    amax, scale = FORMS[:2]
    status, reason, pins = verdict(ARCH, row, amax, "NN", [16, 16, 4, 1])
    expected = [
        {
            "type": "small",
            "variant": "OutputAmaxD",
            "class": "amax",
            "label": "small+OutputAmaxD",
            "layouts": {"NN": status},
            "reasons": {"NN": reason},
            **({"pins": {"NN": pins}} if pins else {}),
            "status": status,
        },
        {
            "type": "small",
            "variant": "DataTypeA=*+DataTypeB=*",
            "class": "conversion",
            "layouts": {"NN": "unreachable"},
            "reasons": {"NN": "2 storage pairs: a rule"},
            "count": 2,
            "status": "unreachable",
        },
        {
            "type": "small",
            "variant": "UseScaleCD",
            "class": "scale",
            "label": "small+UseScaleCD",
            "layouts": {"NN": "unresolved"},
            "reasons": {"NN": coverage._DIED},
            "status": "unresolved",
        },
    ]
    faked.kills = {("small", "NN", scale.name)}
    for cut in ((16, 150), (0, 1)):  # the type whole, and each of its two probes a piece
        cut_at(monkeypatch, cut)
        for workers in (1, 4):
            assert same(coverage.variants(ARCH, [row], workers), expected), (cut, workers)


def test_a_process_killed_once_gives_the_rows_of_an_enumeration_without_it(faked, monkeypatch):
    """When a probe process is killed from outside once, the type is probed again whole and
    its rows are those of an enumeration in which nothing died."""
    cut_at(monkeypatch, (0, 3))
    killed = []
    each = faked.each

    def once(workers, function, calls, setup=None, args=(), tick=None):
        if calls[0][1]["type"] == "real" and not killed:
            killed.append(calls[0])
            raise coverage.ProbeDied("a discovery probe process died before answering")
        return each(workers, function, calls, setup, args, tick)

    monkeypatch.setattr(discovery, "each", once)
    assert same(coverage.variants(ARCH, ROWS, 2), one_process_per_type())
    whole = whole_calls()
    assert killed and killed[0] != whole["real"]  # a piece of the type was killed
    assert [call for call in faked.asked if call[1]["type"] == "real"][-1] == whole["real"]


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("deaths", sorted(DEATHS))
def test_a_probe_that_breaks_its_executor_is_a_dead_process(faked, monkeypatch, deaths, workers):
    """The real ``discovery.each`` and ``discovery.Probes`` over an executor whose process
    runs here. A probe of ``DEATHS`` breaks it, as when TensileLite ends the process."""

    class Executor:
        def __init__(self, **_):
            pass

        def submit(self, run, function, args):
            assert run is discovery._probe and function is coverage._variants_of
            future = concurrent.futures.Future()
            if faked.deadly(args):
                future.set_exception(BrokenProcessPool("died"))
            else:
                audit = {"pid": os.getpid(), "events": 0, "paths": [], "violations": []}
                future.set_result((function(*args), None, audit))
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            pass

    monkeypatch.setattr(discovery, "each", EACH)
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", Executor)
    faked.kills = DEATHS[deaths]
    expected = one_isolated_process_per_type()
    for cut in ((16, 150), (0, 3)):
        cut_at(monkeypatch, cut)
        assert same(coverage.variants(ARCH, ROWS, workers), expected), cut
    faked.kills = set()
    assert same(coverage.variants(ARCH, ROWS, workers), one_process_per_type())


@pytest.mark.parametrize("workers", WORKERS)
def test_no_more_probe_processes_than_workers_run_at_once(faked, monkeypatch, workers):
    """One thread per probe process, ``workers`` of them and no more than there are pieces;
    the types probed again after a death take their turn on the same threads."""
    threads = []

    class Threads(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, max_workers=None, **options):
            threads.append(max_workers)
            super().__init__(max_workers=max_workers, **options)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Threads)
    pieces = sum(PIECES.values()) if workers > 1 else len(PROBES)  # with one worker, whole types
    faked.together = min(workers, pieces)
    assert same(coverage.variants(ARCH, ROWS, workers), one_process_per_type())
    assert threads == [min(workers, pieces)] and len(faked.asked) == pieces
    assert faked.most == min(workers, pieces)  # that many did run together, and no more
    faked.kills = {("complex", "NN", "OutputAmaxD"), ("real", "TT", "UseE")}
    faked.most = 0
    assert same(coverage.variants(ARCH, ROWS, workers), one_isolated_process_per_type())
    assert threads == [min(workers, pieces)] * 2 and faked.most == min(workers, pieces)


def test_progress_hears_of_each_piece_and_of_each_whole_type(faked):
    messages = []
    coverage.variants(ARCH, ROWS, 1, messages.append)
    # With one worker each type is probed whole, in row order.
    assert messages == [
        f"{word} the problem-type variants of {name} on {ARCH}"
        for name in ("real", "small", "complex", "partly", "mx")
        for word in ("checking", "checked")
    ]
    # With more, a report of each piece of a type that is cut, and of each whole type.
    expected = []
    for name, count in PIECES.items():
        for turn in range(1, count + 1):
            part = f" (piece {turn} of {count})" if count > 1 else ""
            expected += [
                f"{word} the problem-type variants of {name} on {ARCH}{part}"
                for word in ("checking", "checked")
            ]
    three = []
    coverage.variants(ARCH, ROWS, 3, three.append)
    assert sorted(three) == sorted(expected) and len(expected) == 2 * sum(PIECES.values())


def test_a_cancelled_job_and_an_error_of_the_caller_stop_the_enumeration(faked):
    def cancelled(message):
        raise Cancelled("the server stopped this job")

    for workers in (1, 2):
        faked.asked.clear()
        with pytest.raises(Cancelled):
            coverage.variants(ARCH, ROWS, workers, cancelled)
        assert 1 <= len(faked.asked) <= sum(PIECES.values())  # stopped at a first report
    faked.asked.clear()
    # An error the caller's ``progress`` raises while a piece is probed is the caller's,
    # whatever its type. It is not taken for a dead probe process, so the type is not probed
    # again and no form of it becomes unresolved. Here it is raised at the type's last report.
    heard = []

    def failing(message):
        heard.append(message)
        if len(heard) >= 2 * PIECES["real"]:
            raise coverage.ProbeDied("raised by the caller")

    with pytest.raises(coverage.ProbeDied, match="raised by the caller"):
        coverage.variants(ARCH, ROWS[:1], 2, failing)
    assert sorted(heard) == sorted(
        f"{word} the problem-type variants of real on {ARCH} (piece {turn} of 4)"
        for turn in (1, 2, 3, 4)
        for word in ("checking", "checked")
    )
    assert len(faked.asked) == PIECES["real"] and whole_calls()["real"] not in faked.asked


def test_a_cancel_heard_of_one_piece_stops_another_that_is_sending_its_rows(tmp_path, monkeypatch):
    """One type in two pieces, two workers, real probe processes. The first piece ends, the
    caller cancels on hearing of it, and the process of the other piece is stopped while it
    is sending its rows. The enumeration ends, and no probe process is left."""
    sending, over = tmp_path / "sending", threading.Event()
    made, senders, said, ended = [], [], [], []

    def let_go():
        """End whatever of the enumeration still waits, at any point it has reached."""
        over.set()
        sending.touch()
        for probes, processes in made:
            for process in list(processes.values()):
                process.kill()
            with contextlib.suppress(AttributeError, OSError):
                probes.pool._result_queue._writer.close()

    class Slow(discovery.Probes):
        """A pool whose executor reads the long answer only once the process that sends it
        is gone. Until then the pipe holds what fits of it and the process writes the rest."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append((self, self.pool._processes))

        def submit(self, function, *args):
            if args[2]["TT"]:  # the piece that answers at length
                reader, processes = self.pool._result_queue._reader, self.pool._processes
                recv = reader.recv

                def late():
                    # The executor lists a process only once its start has returned.
                    until(lambda: over.is_set() or processes)
                    senders[:] = processes.values()
                    sentinels = [process.sentinel for process in senders]
                    sending.touch()
                    while not over.is_set() and not connection.wait(sentinels, 0.05):
                        pass
                    if over.is_set():
                        let_go()
                    return recv()

                reader.recv = late
            return super().submit(function, *args)

    def progress(message):
        said.append(message)
        if message.startswith("checked") or over.is_set():
            raise Cancelled("the server stopped this job")

    def enumeration():
        try:
            coverage.variants(ARCH, [row], 2, progress)
        except BaseException as error:  # noqa: BLE001 - the test inspects it
            ended.append(error)

    monkeypatch.setattr(discovery, "Probes", Slow)
    monkeypatch.setattr(discovery, "WAIT_NOTICE_S", 0.05)
    monkeypatch.setattr(coverage, "WHOLE_PROBES", 0)  # the type's two probes are two pieces
    monkeypatch.setattr(coverage, "_forms_of", lambda row: {"NN": ["one"], "TT": ["two"]})
    monkeypatch.setattr(coverage, "_variants_of", cases.piece)
    row = {"type": "a type", "sending": str(sending)}
    thread = threading.Thread(target=enumeration, daemon=True)
    thread.start()
    try:
        thread.join(cases.PATIENCE)
        assert not thread.is_alive(), "the cancelled enumeration did not end"
        assert len(ended) == 1 and isinstance(ended[0], Cancelled), ended
        # The caller heard of the end of the first piece, once; the other never ended.
        assert [message for message in said if message.startswith("checked")] == [
            f"checked the problem-type variants of a type on {ARCH} (piece 1 of 2)"
        ]
        started = [process for _, processes in made for process in processes.values()]
        assert len(senders) == 1 and len(started) == 2
        assert gone({process.pid for process in started})
    finally:
        let_go()  # an enumeration that hangs is let go, so that a failing test ends
        thread.join(cases.PATIENCE)


@pytest.mark.slow
@needs_generator
def test_the_real_generator_gives_the_rows_of_one_process_per_type(monkeypatch):
    """Two layouts of one real type, 24 forms each. A process per layout, three per layout,
    and with one worker the type whole, give the rows of one process for the whole type."""
    label = "f16->f16/f32"
    row = {
        "type": label,
        "key": coverage.candidates()[label]["key"],
        "ranked_by_origami": True,
        "kernel_family": {"matrix_instruction": [16, 16, 16, 1]},
        "layouts": {layout: {"status": "served"} for layout in ("NN", "TN")},
    }
    every = coverage._forms_of

    def some(row_):
        return {layout: found[:24] for layout, found in every(row_).items()}

    monkeypatch.setattr(coverage, "_forms_of", some)
    forms = some(row)
    assert [len(found) for found in forms.values()] == [24, 24]
    whole = coverage._isolated(REAL_ARCH, row, forms, "mx" not in axes.OWNERS, True)
    assert coverage._valid_variants(whole)
    assert sum(len(entry["layouts"]) for entry in whole if "label" in entry) == 48
    asked, each = [], discovery.each

    def counted(workers, function, calls, *rest):
        asked.append((workers, len(calls)))
        return each(workers, function, calls, *rest)

    monkeypatch.setattr(discovery, "each", counted)
    assert same(coverage.variants(REAL_ARCH, [row], 2), whole)
    assert asked == [(1, 1)] * 2  # a process per layout
    monkeypatch.setattr(coverage, "PIECE_PROBES", 8)
    assert same(coverage.variants(REAL_ARCH, [row], 3), whole)
    assert asked == [(1, 1)] * 8  # and three per layout
    assert same(coverage.variants(REAL_ARCH, [row], 1), whole)
    assert asked == [(1, 1)] * 9  # with one worker, the type whole
