# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The feature probe of a gene space, answered in batches on a library's helpers. The census,
the domains, the counters and the cache are those of the probe that asks one request at a time,
with any number of helpers. The helpers are real spawned processes; the generator is a stub
(``probe_cases``), and TensileLite's where it is available."""

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kintsugi.advisor import jobs
from kintsugi.advisor.zeroshot import coverage, freeze, guard, helpers
from kintsugi.advisor.zeroshot import oracle as oracle_module

from . import probe_cases as cases
from . import spare_slot_cases as slot_cases
from .advisor_cases import needs_generator
from .parallel_harness import stage_facts
from .test_budget_wiring import brought_up
from .test_zeroshot import needs_scorer

pytestmark = needs_generator  # a gene space reads TensileLite's parameter catalog


def space_of(mode):
    from kintsugi.advisor.zeroshot import genes

    return genes.Space(mode, shapes=cases.SHAPES if mode == "mi" else ())


def pools(space):
    """``(references, wider)`` of a probe, chosen as ``Synthesis.open_space`` chooses them
    from a spread of the seed grid. The references have a small first tile and groups of both
    orientations, and the spread also holds large tiles."""
    seeds = space.seeds()
    spread = seeds[:: max(1, len(seeds) // 40)]
    small = [genome for genome in spread if cases.tile(genome)[0] < 8]
    tall = [genome for genome in small if genome["wg0"] > genome["wg1"]][:3]
    flat = [genome for genome in small if genome["wg0"] <= genome["wg1"]][:3]
    assert len(tall) == len(flat) == 3 and any(cases.tile(genome)[0] >= 8 for genome in spread)
    return [genome for genome in small if genome in tall or genome in flat], spread


def view(certificates):
    return [(c.legal, c.reasons, c.state, c.digest, c.genome) for c in certificates]


def outcome(space, oracle):
    """Everything a probe leaves, in the space and in the oracle that answered it. The census
    and the record are compared as text, because the order of their keys is part of them."""
    return {
        "census": json.dumps(space.census),
        "record": json.dumps(space.record(), default=str),
        "domains": sorted(space.domains.items()),
        "inactive": dict(space.inactive),
        "seed_values": dict(space.seed_values),
        "companions": list(space.companions.items()),
        "fragile": set(space.fragile),
        "counters": (oracle.derived, oracle.codegens),
        "cache": list(oracle.cache),
        "certificates": view(oracle.cache.values()),
    }


def same(found, expected):
    """Compare two outcomes part by part, so that a failure names the part."""
    assert list(found) == list(expected)
    for name in expected:
        assert found[name] == expected[name], name


def serial(mode, cached):
    """The outcome of the probe that asks one request at a time, on an oracle without
    helpers. With ``cached`` the spread is derived first, as ``open_space`` derives it."""
    space, oracle = space_of(mode), cases.oracle()
    references, wider = pools(space)
    if cached:
        oracle.derive_many(wider)
    cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    return outcome(space, oracle)


def search_of(mode, pool=None, batched=False):
    """A synthesis that is only what a probe and ``add`` read, on the stub generator.
    With ``batched`` and no pool, its probe asks in batches of an oracle that derives alone."""
    np = pytest.importorskip("numpy")
    from kintsugi.advisor.zeroshot import synth

    state = object.__new__(synth.Synthesis)
    state.mode, state.instruction = mode, cases.SHAPES[0] if mode == "mi" else None
    state.pins, state.train = {}, []
    state.label, state.layout, state.progress = "stub", "NN", lambda message: None
    state.kernels, state.index, state.refused, state.refusals = [], {}, 0, {}
    state.lat = state.adm = state.can = state.util = np.zeros((0, 0))
    state.params = lambda genomes, instruction, search=False: [dict(g) for g in genomes]
    state._utility = lambda new, sizes: (np.ones((len(new), 1)),) * 3
    state._launchable = lambda admitted: admitted
    state.oracle = cases.oracle()
    state.space = space_of(mode)
    if pool is not None:
        state.oracle.use_helpers(pool)
    if pool is not None or batched:
        state.helpers = pool or False
    return state


def mapped(monkeypatch):
    """The name and arguments of every ``HelperPool.map`` from here on."""
    calls = []
    plain = helpers.HelperPool.map

    def record(self, name, arguments, local=None):
        arguments = list(arguments)
        calls.append((name, arguments))
        return plain(self, name, arguments, local)

    monkeypatch.setattr(helpers.HelperPool, "map", record)
    return calls


def assembled(maps):
    """The kernels the helpers were asked for, round by round. Each round ends with one
    request more, of no kernel, which the pool leaves to its owner."""
    return [
        arguments for name, arguments in maps if name == "derive" and type(arguments[0]) is tuple
    ]


def derived(maps):
    """The batches of genomes the helpers were given to derive."""
    return [
        arguments
        for name, arguments in maps
        if name == "derive" and type(arguments[0]) is not tuple
    ]


def unique(keys):
    return list(dict.fromkeys(keys))


def assembling(monkeypatch):
    """The kernels each ``Oracle.assemble_many`` from here on was asked for, as their genome
    keys, each once, in the order asked."""
    calls = []
    plain = oracle_module.Oracle.assemble_many

    def record(self, certificates):
        certificates = list(certificates)
        calls.append(unique(oracle_module.genome_key(c.genome) for c in certificates))
        return plain(self, certificates)

    monkeypatch.setattr(oracle_module.Oracle, "assemble_many", record)
    return calls


# --- the stub generator ------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("mi", "mac"))
def test_the_stub_target_takes_a_probe_through_every_outcome(mode):
    space, oracle = space_of(mode), cases.oracle()
    references, wider = pools(space)
    census = cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    statuses = {entry["status"] for found in census.values() for entry in found.values()}
    assert statuses >= {"same kernel", "legal", "not assembled", "refused"}
    assert census["tlds"]["1"]["status"] == "same kernel"
    # refused on every reference, taken on the wider genomes
    wide = census["tlds"]["2"]
    assert wide["status"] == "legal" and wide["tried"] == len(wider) > len(references)
    assert 0 < wide["carried"] < len(wider) and space.domains["tlds"] == (-1, 0, 2)
    # some kernels that carry it assemble and others do not, so it is kept and fragile
    swap = census["swap"]["True"]
    assert swap["status"] == "legal" and 0 < swap["not_assembled"] < swap["carried"]
    # no kernel that carries it assembles, alone or beside the first companion
    split = census["lsu"]["4"]
    assert split["status"] == "not assembled" and split["not_assembled"] == split["carried"]
    assert split["not_assembled_beside"]["dtva"] is True and 4 not in space.domains["lsu"]
    assert {("lsu", 4), ("swap", True), ("subtile", True)} <= space.fragile
    # taken beside the first companion, and beside a later one; the others were not asked
    assert census["dtvb"]["True"]["beside"] == {"dtva": True}
    assert census["dtvb"]["True"]["alone"] == "the generator derives the kernel without the value"
    assert census["ldstr"]["True"]["beside"] == {"sk": 3}
    assert census["ldstr"]["True"]["alone"] == "LDSTrInst needs a persistent kernel"
    assert space.companions[("ldstr", True)] == (("sk", 3),)
    # refused beside everything, in the generator's most frequent words
    assert all(entry["status"] == "refused" for entry in census["dtl"].values())
    assert census["dtl"]["1"]["reason"].startswith("DirectToLds 1 is not supported on")
    assert census["lsu"]["8"]["status"] == "refused" and space.inactive.keys() >= {"dtl"}
    subtile = census["subtile"]["True"]
    if mode == "mi":  # not assembled beside a feature, taken on another shape beside it
        assert subtile["status"] == "legal" and subtile["beside"] == {
            "mi": cases.SHAPES[1],
            "sk": 3,
        }
        assert space.companions[("subtile", True)] == (("mi", tuple(cases.SHAPES[1])), ("sk", 3))
    else:
        assert subtile["status"] == "dropped" and "subtile" in space.inactive
        assert subtile["not_assembled_beside"] == {
            "sk": 3,
            "reason": f"{cases.NOT_ASSEMBLED}: a subtile of a 16-deep instruction",
        }
    assert space.seed_values == {"dual": True}


@pytest.mark.parametrize("mode, mock", [("mi", False), ("mac", False), ("mac", True)])
def test_a_probe_without_helpers_asks_as_it_always_did(mode, mock):
    """Without ``settle`` nothing is batched. The probe makes the same calls of ``derive`` and
    ``assembles`` as the serial probe, with the same arguments, in the same order. A mock,
    which has every attribute one looks up on it, is a plain callable too."""
    calls, found = {}, {}
    probes = {
        "then": cases.serial_probe,
        "now": lambda space, *arguments, **options: space.probe(*arguments, **options),
    }
    for name, probe in probes.items():
        space, oracle = space_of(mode), cases.oracle()
        references, wider = pools(space)
        log = calls[name] = []

        def derive(genomes, log=log, oracle=oracle):
            log.append(("derive", [oracle_module.genome_key(genome) for genome in genomes]))
            return oracle.derive_many(genomes)

        def assembles(certificate, log=log, oracle=oracle):
            log.append(("assembles", oracle_module.genome_key(certificate.genome)))
            return oracle.assembles(certificate)

        if mock:
            derive, assembles = Mock(side_effect=derive), Mock(side_effect=assembles)
        probe(space, references, derive, assembles, wider=wider)
        found[name] = outcome(space, oracle)
    assert len(calls["then"]) > 60 and calls["now"] == calls["then"]
    same(found["now"], found["then"])


def forbidden(*_arguments, **_options):
    raise AssertionError("a library without helpers assembles with its oracle's own method")


def test_a_search_without_helpers_assembles_with_its_oracle_as_before():
    """The oracle's ``assembles`` is given a certificate as the oracle made it, whatever it
    is. The search's own ``_assembles``, which reads a certificate's Solution, is for
    certificates a helper derived."""
    expected = serial("mac", False)
    search = search_of("mac")
    search._assembles = forbidden
    search._probe_space(*pools(search.space))
    same(outcome(search.space, search.oracle), expected)
    # another instruction shape, with a stand-in oracle whose certificates have no Solution
    kernel = SimpleNamespace(legal=True, reasons=[], state={"MatrixInstruction": [16, 16, 32, 1]})
    asked = []
    search.oracle = SimpleNamespace(
        derive_many=lambda params: [kernel],
        assembles=lambda certificate: asked.append(certificate),
    )
    search.scorer = SimpleNamespace(probe=lambda fields, shape: {"status": "ok", "mi_known": True})
    assert search._usable([16, 16, 32, 1]) == {"status": "legal"} and asked == [kernel]
    search.helpers = False  # as with helpers, the search's own way
    with pytest.raises(AssertionError, match="without helpers"):
        search._usable([16, 16, 32, 1])


@pytest.mark.parametrize("count", (0, 1, 2, 4))
@pytest.mark.parametrize("mode, cached", [("mi", True), ("mac", True), ("mi", False)])
def test_a_batched_probe_leaves_what_the_serial_probe_leaves(mode, cached, count, monkeypatch):
    """Batches are derived in another order than one request at a time, by other processes.
    The census, the counters, the certificates and the order of the cache do not show it."""
    expected = serial(mode, cached)
    maps, wanted = mapped(monkeypatch), assembling(monkeypatch)
    pool = helpers.HelperPool(count) if count else None
    try:
        search = search_of(mode, pool, batched=True)
        references, wider = pools(search.space)
        if cached:
            search._derive(wider)
        search._probe_space(references, wider)
        found = outcome(search.space, search.oracle)
    finally:
        report = pool.close() if pool else None
    same(found, expected)
    # the requests went out as batches, far fewer of them than requests one at a time
    batches = derived(maps)
    if not count:
        assert not maps
        return
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0] * count
    assert 2 < len(batches) < 80 and max(map(len, batches)) > 60
    # helpers derived and assembled, so their certificates carry no Solution, and this
    # process assembled fewer kernels than were to be assembled
    assert any(c.legal and c.solution is None for c in search.oracle.cache.values())
    kernels = assembled(maps)
    assert kernels and all(kernels) and max(map(len, kernels)) > 8
    assert all(request[0] == oracle_module.ASSEMBLE for batch in kernels for request in batch)
    assert len(search.oracle.assembled) < sum(map(len, wanted))


# In the spare mode of a build the library's pool starts its helpers for work, as many as it
# is lent. Lent none; two that are up before the spread is derived; three that come up after it.
@pytest.mark.parametrize("before, after", [(0, 0), (2, 2), (0, 3)])
def test_a_pool_that_starts_helpers_for_work_answers_the_probe_as_a_library_alone_does(
    before, after, monkeypatch
):
    space, oracle = space_of("mi"), cases.oracle()
    references, wider = pools(space)
    oracle.derive_many(wider)
    cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected, runs = outcome(space, oracle), list(oracle.assembled)
    maps, wanted = mapped(monkeypatch), assembling(monkeypatch)
    lent = {"now": before}
    pool = helpers.HelperPool(4, allowed=lambda: lent["now"])
    try:
        search = search_of("mi", pool)
        if before:
            brought_up(pool, before)
        search._derive(wider)
        if not before:
            assert pool.report()["helpers"] == []  # lent nothing yet, so derived in this process
        if after > before:
            lent["now"] = after
            brought_up(pool, after)
        search._probe_space(references, wider)
        found = outcome(search.space, search.oracle)
    finally:
        report = pool.close()
    same(found, expected)
    assert report["clean"] and len(report["helpers"]) == after
    assert report["failed"] is None and wanted and len(runs) > 20
    if not after:  # nothing was ever shared, and no certificate lacks its Solution
        assert not maps and all(c.solution for c in search.oracle.cache.values() if c.legal)
        # no kernel had a verdict, so the loops assembled each at its point, as the probe
        # asked one request at a time assembles them, in that order
        assert search.oracle.assembled == runs
        return
    # the helpers derived and assembled, in more batches than a pool without any is asked
    # for, because the third pass goes on ahead while its kernels have verdicts
    assert any(c.legal and c.solution is None for c in search.oracle.cache.values())
    assert assembled(maps) and len(search.oracle.assembled) < len(runs)
    assert len(wanted) > 4 and not search.oracle.beside


# Three helpers that are up; then each has a CPU slot for a call, or none, as its script says.
@pytest.mark.parametrize("script", ["N", "YN", "NNY", "YYN"])
def test_a_probe_is_the_same_whichever_calls_the_helpers_had_no_slot_for(tmp_path, script):
    """A helper without a CPU slot hands its call back. A genome it hands back is derived by
    the library's process; a kernel it hands back has no verdict, and the loop assembles it
    at its point. Nothing waits for a slot, and the probe leaves what it leaves alone."""
    expected = serial("mi", True)
    switch = tmp_path / "slots"
    switch.touch()
    pool = helpers.HelperPool(3, allowed=lambda: 3, slots=slot_cases.Scripted(script, str(switch)))
    try:
        search = search_of("mi", pool)
        references, wider = pools(search.space)
        brought_up(pool, 3)
        switch.unlink()
        search._derive(wider)
        search._probe_space(references, wider)
        found = outcome(search.space, search.oracle)
    finally:
        report = pool.close()
    same(found, expected)
    assert report["clean"] and report["failed"] is None and len(report["helpers"]) == 3
    assert not search.oracle.beside


# Domains no registry gives, with a value twice and values that are equal with another text
# (True and 1). The serial loops ask a later one only where the first left it untaken.
ODD = {
    "dtva": (False, True, 1),  # the second is kept, so its equal is never asked
    "dtvb": (False, True, 1),  # dropped alone, so both are asked, with different genomes
    "lsu": (1, 2, 2, 4, 4, 8),  # 2 is kept; 4 never assembles and is asked again each time
    "tlds": (-1, 0, 1, 2, 2),  # 2 is taken on the wider genomes; its repeat is not asked there
}


@pytest.mark.parametrize("count", (0, 2))
def test_repeated_and_equal_values_are_asked_as_the_serial_probe_asks_them(count):
    space, oracle = space_of("mac"), cases.oracle()
    space.domains.update(ODD)
    references, wider = pools(space)
    census = cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected = outcome(space, oracle)
    assert census["dtva"].keys() == {"True"} and census["dtvb"].keys() == {"True", "1"}
    assert census["dtvb"]["1"]["beside"] == {"dtva": True}
    assert space.domains["dtvb"] == (False, True, 1) and space.domains["lsu"] == (1, 2)
    pool = helpers.HelperPool(count) if count else None
    try:
        search = search_of("mac", pool, batched=True)
        search.space.domains.update(ODD)
        search._probe_space(references, wider)
        same(outcome(search.space, search.oracle), expected)
    finally:
        if pool is not None:
            pool.close()


def trapped(references, wider, at, how):
    """The pools of a probe with the reference ``at`` trapped (``probe_cases.ProbeOracle``)."""
    marked = dict(references[at], trap=how)
    return [
        [marked if genome == references[at] else genome for genome in pool]
        for pool in (references, wider)
    ]


def rewinds(monkeypatch):
    """The ``derived`` counter of an oracle at each ``Oracle.rewind`` from here on."""
    seen = []
    plain = cases.ProbeOracle.rewind

    def record(self, start, counters):
        seen.append(self.derived)
        return plain(self, start, counters)

    monkeypatch.setattr(cases.ProbeOracle, "rewind", record)
    return seen


LAST, FIRST = ["assemble", "tlds", 0], ["assemble", "dtva", True]
EXIT = ["exit", "dtva", True]
FAILURES = {
    "assemble": oracle_module.ToolError,
    "files": OSError,
    "exit": SystemExit,
    "derive": RuntimeError,
    "derive-exit": SystemExit,
}


def left_by(space, oracle):
    """What a probe that failed leaves in the space, and in the oracle with every certificate
    it holds, those cached before the probe among them."""
    return {
        "census": json.dumps(space.census),
        "companions": list(space.companions.items()),
        "fragile": set(space.fragile),
        "counters": (oracle.derived, oracle.codegens),
        "cache": list(oracle.cache),
        "certificates": view(oracle.cache.values()),
    }


# The assembler fails on the last kernel of the first pass, or on its first, wherever the kernel
# is assembled, first in a helper, which is no answer, then in the library's own attempt. The
# generator exits on that first kernel; it fails, or exits, on a request of the third pass.
@pytest.mark.parametrize(
    "how, at, count",
    [
        (LAST, -1, 0),
        (LAST, -1, 2),
        (FIRST, 0, 2),
        (EXIT, 0, 0),
        (EXIT, 0, 2),
        ("derive", 0, 0),
        ("derive", 0, 2),
        ("derive-exit", 0, 0),
        ("derive-exit", 0, 2),
    ],
)
def test_a_probe_that_fails_in_batches_fails_as_the_serial_probe_fails(how, at, count, monkeypatch):
    """A batch has derived more than the serial probe derives before the failure. The probe
    is asked again one request at a time by the library's process alone, from where it began.
    That gives the same error, and the same space, counters and certificates as without
    helpers, whichever process met the failure. What was cached before the probe stays."""
    space, oracle = space_of("mac"), cases.oracle()
    references, wider = trapped(*pools(space), at, how)
    oracle.derive_many(wider)
    error = FAILURES[how if type(how) is str else how[0]]
    with pytest.raises(error, match="trapped") as serial:
        cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected = left_by(space, oracle)
    assert expected["counters"][0] > len(wider) + 20 and len(expected["census"]) > 20
    rewound = rewinds(monkeypatch)
    pool = helpers.HelperPool(count) if count else None
    try:
        search = search_of("mac", pool, batched=True)
        early = search._derive(wider)
        assert not count or any(certificate.solution is None for certificate in early)
        with pytest.raises(error, match="trapped") as batched:
            search._probe_space(references, wider)
    finally:
        if pool is not None:
            pool.close()
    assert str(batched.value) == str(serial.value)
    same(left_by(search.space, search.oracle), expected)
    # the batches had derived more than that when they failed
    assert len(rewound) == 1 and rewound[0] > expected["counters"][0]


# The tool fails in a helper, as when too many run at once; a helper fails with an error that
# cannot be printed, or whose type cannot be asked for its name.
@pytest.mark.parametrize("how", ("crowded", "mute", "nameless"))
def test_a_failure_in_a_helper_is_no_verdict_and_never_the_librarys(how, monkeypatch):
    """Whatever fails in a helper leaves the kernel without a verdict. The loop then makes
    the library's own attempt at it, at its own point, with every helper idle. The probe
    goes on with its helpers, and leaves what the probe asked one request at a time leaves."""
    space, oracle = space_of("mac"), cases.oracle()
    references, wider = trapped(*pools(space), 0, [how, "dtva", True])
    cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected = outcome(space, oracle)
    rewound, maps = rewinds(monkeypatch), mapped(monkeypatch)
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        search._probe_space(references, wider)
        same(outcome(search.space, search.oracle), expected)
        # the first kernel of the first assembly batch went to a helper and failed there
        first = assembled(maps)[0][0]
        assert first[1]["trap"][0] == how and first[1]["dtva"] is True
        assert search.oracle.assembled.count(oracle_module.genome_key(first[1])) == 1
        assert search.oracle._helpers is pool and len(assembled(maps)) > 1
        assert not search.oracle.beside
    assert not rewound and pool.report()["clean"] and pool.report()["failed"] is None


# Alone in batches, and with two helpers.
@pytest.mark.parametrize("count", (0, 2))
def test_a_tool_that_fails_in_the_librarys_own_attempt_fails_it_as_without_helpers(
    count, monkeypatch
):
    """The assembler fails on a kernel in a helper, which is no verdict, and in the attempt
    the loop then makes at it in the library's own process, which is the library's failure.
    That leaves the error, the derivation count, the space and the cache of a probe asked one
    request at a time whose attempt at that kernel fails. Asked again for the counters, the
    probe is given that failure at that point, so the kernel is not tried a second time,
    which would pass."""
    space, oracle = space_of("mac"), cases.oracle()
    references, wider = trapped(*pools(space), 0, ["flaky", "dtva", True])
    oracle.derive_many(wider)
    monkeypatch.setattr(cases.ProbeOracle, "owner_failures", 1)
    with pytest.raises(oracle_module.ToolError, match="trapped") as serial:
        cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected, flaky = left_by(space, oracle), oracle.assembled[-1]
    assert cases.ProbeOracle.owner_failures == 0 and oracle.assembled.count(flaky) == 1
    monkeypatch.setattr(cases.ProbeOracle, "owner_failures", 1)
    rewound = rewinds(monkeypatch)
    pool = helpers.HelperPool(count) if count else None
    try:
        search = search_of("mac", pool, batched=True)
        early = search._derive(wider)
        assert not count or any(certificate.solution is None for certificate in early)
        with pytest.raises(oracle_module.ToolError, match="trapped") as shared:
            search._probe_space(references, wider)
    finally:
        if pool is not None:
            pool.close()
    assert str(shared.value) == str(serial.value)
    same(left_by(search.space, search.oracle), expected)
    # one attempt of the library's process at that kernel, as without helpers
    assert search.oracle.assembled.count(flaky) == 1 and cases.ProbeOracle.owner_failures == 0
    assert not search.oracle.beside
    # the batches had derived more than that when the attempt failed
    assert len(rewound) == 1 and rewound[0] > expected["counters"][0]


# Alone in batches, and with two helpers, which have no verdict for the kernel.
@pytest.mark.parametrize("count", (0, 2))
def test_a_kernel_two_requests_carry_is_assembled_for_each_as_without_helpers(count):
    """One genome is in both pools, so a value that never assembles on it is asked again on
    the wider genomes, which is the same kernel. Where no helper has a verdict, the library's
    process assembles it for each of the two requests, as without helpers. The tool failing
    the second time fails the probe as it fails the probe asked one request at a time, and
    asked again for the counters the probe tries nothing a third time."""
    space, oracle = space_of("mac"), cases.oracle()
    seed = dict(pools(space)[0][0], trap=["twice", "lsu", 4])
    references, wider = [seed], [seed]
    with pytest.raises(oracle_module.ToolError, match="trapped") as serial:
        cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected, twice = left_by(space, oracle), oracle.assembled[-1]
    assert oracle.assembled.count(twice) == 2
    assert json.loads(expected["census"])["lsu"]["4"]["status"] == "not assembled"
    pool = helpers.HelperPool(count) if count else None
    try:
        search = search_of("mac", pool, batched=True)
        with pytest.raises(oracle_module.ToolError, match="trapped") as shared:
            search._probe_space(references, wider)
    finally:
        if pool is not None:
            pool.close()
    assert str(shared.value) == str(serial.value)
    same(left_by(search.space, search.oracle), expected)
    assert search.oracle.assembled.count(twice) == 2 and not search.oracle.beside


def test_a_failure_the_probe_asked_again_does_not_meet_is_still_the_librarys():
    """Batches fail where the probe asked one request at a time does not. The failure stands,
    and the space is left as that probe leaves it."""
    search = search_of("mac", batched=True)
    asked = []

    def probe(references, derive, assembles=None, wider=(), **hooks):
        asked.append(sorted(hooks))
        if hooks:
            raise oracle_module.ToolError("the assembler could not run: too many processes")

    search.space = SimpleNamespace(probe=probe, census={"mi": {}}, companions={})
    with pytest.raises(oracle_module.ToolError, match="too many processes"):
        search._probe_space([], [])
    assert asked == [["many", "settle"], []] and search.space.census == {"mi": {}}


def test_a_failure_of_the_helpers_or_the_end_of_the_job_is_not_asked_again(monkeypatch):
    references, wider = trapped(*pools(space_of("mac")), 0, "helper")
    rewound = rewinds(monkeypatch)
    # the first genome of a batch goes to a helper, and only a helper fails on this one
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        with pytest.raises(helpers.HelperError, match="failed: RuntimeError: the stub generator"):
            search._probe_space(references, wider)
        assert search.oracle._helpers is pool
    with helpers.HelperPool(2, cancelled=lambda: True) as pool:
        search = search_of("mac", pool)
        with pytest.raises(jobs.Cancelled):
            search._probe_space(*pools(search.space))
        assert search.oracle._helpers is pool and not search.oracle.cache
    assert not rewound


def test_a_probe_without_an_assembler_is_batched_the_same(monkeypatch):
    space, oracle = space_of("mac"), cases.oracle()
    references, wider = pools(space)
    cases.serial_probe(space, references, oracle.derive_many, None, wider)
    expected = outcome(space, oracle)
    assert not space.fragile and space.domains["lsu"] == (1, 2, 4)
    maps = mapped(monkeypatch)
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        settle = lambda genomes: search.oracle.in_order(0, genomes)  # noqa: E731
        search.space.probe(references, search._derive, None, wider=wider, settle=settle)
        same(outcome(search.space, search.oracle), expected)
    assert maps and not assembled(maps)


def batched(space, oracle, references, wider):
    """The probe with the hooks a search gives it, on an oracle that derives alone. Ahead of
    a loop every kernel is given its verdict, as helpers that answer all give it, and each
    assembly point takes one. Returns the certificates of the points that found none and
    assembled the kernel themselves."""
    ahead, direct, start = {}, [], len(oracle.cache)

    def many(certificates):
        said = [oracle.assembles(certificate) for certificate in certificates]
        for certificate, verdict in zip(certificates, said):
            ahead.setdefault(id(certificate), []).append(verdict)
        return said

    def assembles(certificate):
        if ahead.get(id(certificate)):
            return ahead[id(certificate)].pop(0)
        direct.append(certificate)
        return oracle.assembles(certificate)

    space.probe(
        references,
        oracle.derive_many,
        assembles,
        wider=wider,
        settle=lambda genomes: oracle.in_order(start, genomes),
        many=many,
    )
    assert not any(ahead.values())  # every verdict given ahead was taken, each once
    return direct


@pytest.mark.parametrize("values, repeated", [((2, 4), False), ((4, 4, 2), True)])
def test_values_one_text_names_are_each_given_their_own_answer(values, repeated):
    """Values of a domain have one ``repr``, and one of them is listed twice. The loops ask
    for each as they do without batches, whatever the values read. The repeat is not asked
    ahead, so its kernels are assembled at their points."""
    odd = {"lsu": (1, *map(cases.Quiet, values))}
    assert len({repr(value) for value in odd["lsu"][1:]}) == 1 and str(odd["lsu"][1]) != "n"
    space, oracle = space_of("mac"), cases.oracle()
    space.domains.update(odd)
    references, wider = pools(space)
    census = cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected = outcome(space, oracle)
    assert census["lsu"]["2"]["status"] == "legal" and space.domains["lsu"] == (1, 2)
    assert census["lsu"]["4"]["status"] == "not assembled"
    space, oracle = space_of("mac"), cases.oracle()
    space.domains.update(odd)
    assert bool(batched(space, oracle, references, wider)) is repeated
    same(outcome(space, oracle), expected)


def test_a_value_is_never_asked_for_its_repr():
    """A value whose ``repr`` raises is probed the same way, batched or not."""
    odd = {"lsu": (1, cases.Mute(2), cases.Mute(4))}
    space, oracle = space_of("mac"), cases.oracle()
    space.domains.update(odd)
    references, wider = pools(space)
    cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected = outcome(space, oracle)
    for ahead in (False, True):
        space, oracle = space_of("mac"), cases.oracle()
        space.domains.update(odd)
        if ahead:
            assert not batched(space, oracle, references, wider)
        else:
            space.probe(references, oracle.derive_many, oracle.assembles, wider=wider)
        same(outcome(space, oracle), expected)


def test_a_companion_listed_twice_is_asked_and_assembled_as_often_as_the_loops_ask():
    """A shape listed twice among the instruction shapes is the same request in two rounds.
    Each is asked ahead, and each of its two asks takes one verdict, so nothing is assembled
    again."""
    from kintsugi.advisor.zeroshot import genes

    shapes = [cases.SHAPES[0], cases.SHAPES[1], cases.SHAPES[1]]
    space, oracle = genes.Space("mi", shapes=shapes), cases.oracle()
    references, wider = pools(space)
    census = cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected, runs = outcome(space, oracle), len(oracle.assembled)
    assert census["lsu"]["4"]["status"] == "not assembled"  # beside each listing of the shape
    space, oracle = genes.Space("mi", shapes=shapes), cases.oracle()
    assert not batched(space, oracle, references, wider)
    same(outcome(space, oracle), expected)
    assert len(oracle.assembled) == runs


def test_only_the_rounds_of_the_third_pass_read_what_a_batch_said():
    """Ahead of the first two loops the helpers are asked and what they said is not read
    here, so it may be anything. The rounds of the third pass read it, and where it is no
    verdict they stop; the loops then assemble every kernel at its point."""
    space, oracle = space_of("mac"), cases.oracle()
    references, wider = pools(space)
    cases.serial_probe(space, references, oracle.derive_many, oracle.assembles, wider)
    expected, runs = outcome(space, oracle), list(oracle.assembled)
    space, oracle = space_of("mac"), cases.oracle()
    start, asked = len(oracle.cache), []

    def many(certificates):
        asked.append(len(certificates))
        return object() if len(asked) < 3 else [object()] * len(certificates)

    space.probe(
        references,
        oracle.derive_many,
        oracle.assembles,
        wider=wider,
        settle=lambda genomes: oracle.in_order(start, genomes),
        many=many,
    )
    same(outcome(space, oracle), expected)
    assert len(asked) >= 3 and all(asked) and oracle.assembled == runs


def test_a_batch_of_kernels_only_fills_verdicts(tmp_path):
    """``assemble_many`` asks the helpers and nothing else. It gives a verdict for each kernel
    in the order asked, or none where a helper failed in any way; it raises nothing of the
    tool or the generator, counts and caches nothing, and this process assembles no kernel."""
    plain = cases.oracle()
    genomes = [dict(genome, swap=True) for genome in pools(space_of("mac"))[1][:12]]
    failed = {3: "crowded", 5: "mute", 7: "exit", 9: "nameless"}  # the ways a helper fails
    for index, how in failed.items():
        genomes[index]["trap"] = [how, "swap", True]
    certificates = plain.derive_many(genomes)
    expected = {i: plain.assembles(c) for i, c in enumerate(certificates) if i not in failed}
    assert None in expected.values() and any(expected.values())
    with helpers.HelperPool(2) as pool:
        shared = cases.oracle()
        shared.use_helpers(pool)
        certificates = shared.derive_many(genomes)
        assert any(c.solution is None for c in certificates)
        counters, cache = (shared.derived, shared.codegens), list(shared.cache)
        # in the order asked, a kernel listed twice among them
        said = shared.assemble_many([*certificates, *certificates[:5]])
        for position, verdict in enumerate(said):
            index = position % len(certificates)
            if index in failed:  # one constant, whatever failed, with nothing of the error
                assert verdict == oracle_module.UNANSWERED
                assert not oracle_module.answered(verdict)
            else:
                assert verdict == expected[index] and oracle_module.answered(verdict)
        assert (shared.derived, shared.codegens) == counters and list(shared.cache) == cache
        assert not shared.assembled and pool.report()["failed"] is None
        # one kernel alone is asked of a helper too
        assert shared.assemble_many(certificates[:1]) == [expected[0]] and not shared.assembled
    # without helpers there is no verdict at all
    alone = plain.assemble_many(plain.derive_many(genomes))
    assert len(alone) == len(genomes) and not any(map(oracle_module.answered, alone))
    assert plain.assemble_many([]) == []
    # nor from helpers that have no CPU slot, which hand every kernel back, and nothing waits
    switch = tmp_path / "slots"
    switch.touch()
    slots = slot_cases.Scripted("N", str(switch))
    with helpers.HelperPool(2, allowed=lambda: 2, slots=slots) as pool:
        shared = cases.oracle()
        shared.use_helpers(pool)
        certificates = shared.derive_many(genomes)
        brought_up(pool, 2)
        said = shared.assemble_many(certificates[:3])  # with a slot each they give verdicts
        assert said == [expected[index] for index in range(3)]
        switch.unlink()
        none = shared.assemble_many(certificates)
        assert len(none) == len(genomes) and not any(map(oracle_module.answered, none))
        assert not shared.assembled and pool.report()["failed"] is None


def test_the_cache_takes_the_order_of_requests_made_one_at_a_time():
    oracle = cases.oracle()
    seeds = pools(space_of("mac"))[1]
    oracle.derive_many(seeds[:4])
    start, early = len(oracle.cache), list(oracle.cache)
    rounds = [seeds[4:8], [dict(genome, sk=3) for genome in seeds[:6]]]
    oracle.derive_many([genome for pair in zip(*rounds) for genome in pair])  # round by round
    oracle.derive_many(rounds[1][4:])
    counters = (oracle.derived, oracle.codegens)
    # one at a time, the first list, then the second, with repeats and a genome cached before
    turn = [*rounds[0], seeds[1], *rounds[1], rounds[0][2]]
    oracle.in_order(start, turn)
    wanted = [oracle_module.genome_key(genome) for genome in (*rounds[0], *rounds[1])]
    assert list(oracle.cache) == early + wanted
    assert (oracle.derived, oracle.codegens) == counters == (14, 14)
    # what the order does not name stays where it was, before what it names
    oracle.derive_many([dict(seeds[0], sk=4), dict(seeds[0], sk=5)])
    oracle.in_order(start + 10, [dict(seeds[0], sk=4)])
    assert list(oracle.cache)[-2:] == [
        oracle_module.genome_key(dict(seeds[0], sk=value)) for value in (5, 4)
    ]


def added(search, calls=None, between=None):
    """What ``add`` leaves of two batches that hold fragile kernels, after the probe. That is
    rows, kernels, the refusals in their order, counters and cache, and the kernels each
    ``add`` had this process assemble, each once, in their order. ``calls`` (``assembling``)
    is emptied once the probe is done, and ``between`` is called then."""
    references, wider = pools(search.space)
    search._derive(wider)
    search._probe_space(references, wider)
    assert search.space.fragile
    if between is not None:
        between()
    base = wider[::5]
    batch = [dict(genome, swap=True) for genome in base]
    batch += [dict(genome, lsu=4) for genome in base[:3]] + base[:2]
    batch += [dict(genome, subtile=True, sk=3) for genome in base[:3]]
    batch += [dict(genome, dtl=1) for genome in base[:2]] + batch[:4]
    if calls is not None:
        del calls[:]
    rows, assembled_by = [], []
    for genomes in (batch, batch[3:] + [dict(g, swap=True, sk=4) for g in base]):
        before = len(search.oracle.assembled)
        rows.append(search.add(genomes))
        assembled_by.append(unique(search.oracle.assembled[before:]))
    return {
        "assembled": assembled_by,
        "rows": rows,
        "kernels": [(c.digest, c.genome_compact) for c in search.kernels],
        "index": dict(search.index),
        "refused": search.refused,
        "refusals": list(search.refusals.items()),
        "counters": (search.oracle.derived, search.oracle.codegens),
        "cache": list(search.oracle.cache),
    }


# A library alone, with two helpers, and with a pool that starts its helpers for work and is
# lent two once the probe is done.
@pytest.mark.parametrize("count, late", [(0, False), (2, False), (2, True)])
def test_fragile_kernels_of_a_batch_are_assembled_side_by_side(count, late, monkeypatch):
    expected = added(search_of("mac"))
    refusals = dict(expected["refusals"])
    assert sum(count for why, count in refusals.items() if why.startswith("assembler: ")) > 12
    assert len(expected["kernels"]) > 5 and len(refusals) >= 4
    # what the library's process assembles, one kernel at a time, when it has no helpers
    kernels = expected.pop("assembled")
    assert len(kernels) == 2 and min(map(len, kernels)) > 6
    maps, calls = mapped(monkeypatch), assembling(monkeypatch)
    lent, pool = {"now": 0}, None

    def lend():
        lent["now"] = count
        brought_up(pool, count)

    if late:
        pool = helpers.HelperPool(4, allowed=lambda: lent["now"])
    elif count:
        pool = helpers.HelperPool(count)
    try:
        search = search_of("mac", pool, batched=True)
        found = added(search, calls, lend if late else None)
    finally:
        report = pool.close() if pool else None
    local = found.pop("assembled")
    same(found, expected)
    # each ``add`` asked for exactly those kernels, as one batch
    assert calls == kernels
    if not count:
        assert local == kernels and not maps
        return
    # and the helpers answered every kernel of both, so this process assembled none
    assert report["clean"] and len(report["helpers"]) == count
    assert assembled(maps) and local == [[], []] and not search.oracle.beside


TOOL, FILES, EXITS = (["assemble", "swap", True], ["files", "swap", True], ["exit", "swap", True])


def left_by_add(search):
    """What an ``add`` that raised leaves in the search and in its oracle. That is what its
    loop had recorded of the kernels before the one that failed, the counters and the cache."""
    return {
        "index": dict(search.index),
        "refused": search.refused,
        "refusals": list(search.refusals.items()),
        "compact": [getattr(c, "genome_compact", None) for c in search.oracle.cache.values()],
        "kernels": len(search.kernels),
        "counters": (search.oracle.derived, search.oracle.codegens),
        "cache": list(search.oracle.cache),
    }


# The kernels of an assembly batch are given to the helpers, and what a helper cannot answer
# the library's process assembles after the batch, in the order asked. The tool fails on the
# first kernel; or on the first while the last cannot be written, or the generator exits on
# the last; or the other way round.
@pytest.mark.parametrize(
    "first, last",
    [(TOOL, None), (TOOL, FILES), (FILES, TOOL), (FILES, EXITS), (TOOL, EXITS), (EXITS, TOOL)],
)
def test_a_failure_in_a_helper_is_the_error_of_the_library_without_helpers(
    first, last, monkeypatch
):
    """``add`` raises the failure of the first kernel in its order, at that kernel's turn in
    its loop, as it does without helpers. It is not a failure of the helper, and not the one
    this process happened to meet. What the loop recorded before it is the same."""
    plain = search_of("mac")
    references, wider = pools(plain.space)
    plain._probe_space(references, wider)
    batch = [dict(genome, swap=True) for genome in wider[::5]]
    batch[0]["trap"] = first
    if last:
        batch[-1]["trap"] = last
    error = FAILURES[first[0]]
    with pytest.raises(error, match="trapped") as serial:
        plain.add(batch)
    maps = mapped(monkeypatch)
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        search._probe_space(references, wider)
        with pytest.raises(error, match="trapped") as shared:
            search.add(batch)
    # the helpers were asked for the kernels of the batch, the first and the last among them
    asked = next(round_ for round_ in assembled(maps) if round_[0][1] == batch[0])
    assert asked[-2][1] == batch[-1] and asked[-1][1] is None and len(asked) > 4
    assert type(shared.value) is type(serial.value) is error
    assert str(shared.value) == str(serial.value)
    same(left_by_add(search), left_by_add(plain))
    assert not search.oracle.beside


def test_what_is_collected_ahead_of_the_loop_of_add_raises_nothing():
    """With a fragile value that cannot be printed, finding the kernels that carry a fragile
    value raises (the pairs are sorted by their text). Ahead of the loop, where the kernels to
    ask the helpers for are collected, that is nothing. No helper is asked, and the loop
    raises it at its first legal kernel, after it recorded the refusal before it, as without
    helpers."""
    plain = search_of("mac")
    wider = pools(plain.space)[1]
    batch = [dict(wider[0], dtl=1), wider[1], wider[2]]
    plain.space.fragile = {("lsu", cases.Mute(4))}
    with pytest.raises(RuntimeError, match="has no repr") as serial:
        plain.add(batch)
    expected = left_by_add(plain)
    assert expected["refused"] == 1 and len(expected["refusals"]) == 1
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        search.space.fragile = {("lsu", cases.Mute(4))}
        with pytest.raises(RuntimeError, match="has no repr") as shared:
            search.add(batch)
    assert str(shared.value) == str(serial.value)
    same(left_by_add(search), expected)


def test_the_librarys_process_assembles_nothing_while_a_helper_works(monkeypatch):
    """The generator exits on the last kernel of an ``add`` batch. The tool would fail on the
    first in the library's own process while a helper still has work, a failure of the
    moment. That process assembles only in its loop, after the batch, with every helper
    idle, so nothing hides the exit, which is what ``add`` raises without helpers. It is
    raised at the last kernel's turn, so the loop has recorded the kernels before it, as it
    has without helpers."""
    plain = search_of("mac")
    references, wider = pools(plain.space)
    plain._probe_space(references, wider)
    # the references first (half of them assemble with swapped sources), some of them twice
    batch = [dict(genome, swap=True) for genome in [*references, *wider[::5]]]
    batch[0]["trap"], batch[-1]["trap"] = ["beside", "swap", True], EXITS
    with pytest.raises(SystemExit, match="trapped") as serial:
        plain.add(batch)
    maps = mapped(monkeypatch)
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        search._probe_space(references, wider)
        with pytest.raises(SystemExit, match="trapped") as shared:
            search.add(batch)
        # the helpers were asked for both kernels; this process tried only the one they left
        asked = next(round_ for round_ in assembled(maps) if round_[0][1] == batch[0])
        assert asked[-2][1] == batch[-1] and asked[-1][1] is None
        assert oracle_module.genome_key(batch[0]) not in search.oracle.assembled
        assert search.oracle.assembled[-1] == oracle_module.genome_key(batch[-1])
        assert not search.oracle.beside
    assert str(shared.value) == str(serial.value)
    # the loop had recorded kernels and refusals when the last kernel failed
    expected = left_by_add(plain)
    assert len(expected["index"]) >= 2 and sum(1 for g in expected["compact"] if g) >= 2
    assert expected["refused"] >= 2 and expected["kernels"] == 0
    same(left_by_add(search), expected)


def test_a_derivation_that_raises_while_a_kernel_is_assembled_is_not_counted():
    """A helper has no answer for the first kernel of an ``add`` batch, and the generator
    fails when the library's process derives that kernel's genome again for its Solution (a
    helper derived it). The failure is raised with the counters where a library without
    helpers has them, which derives nothing a second time."""
    plain = search_of("mac")
    references, wider = pools(plain.space)
    plain._probe_space(references, wider)
    batch = [dict(genome, swap=True) for genome in wider[::5]]
    batch[0]["trap"] = ["reread", "swap", True]
    plain.add(batch)  # every certificate has its Solution, so nothing is derived again
    with helpers.HelperPool(2) as pool:
        search = search_of("mac", pool)
        search._probe_space(references, wider)
        with pytest.raises(RuntimeError, match="a genome it derived before"):
            search.add(batch)
        assert search.oracle.cache[oracle_module.genome_key(batch[0])].solution is None
    counters = (search.oracle.derived, search.oracle.codegens)
    assert counters == (plain.oracle.derived, plain.oracle.codegens)
    assert list(search.oracle.cache) == list(plain.oracle.cache)


# --- TensileLite's generator -------------------------------------------------------------------


@pytest.fixture(scope="module")
def ready():
    """Skip the tests of an architecture the local ROCm compiler cannot assemble for."""
    seen = {}

    def check(arch):
        if arch not in seen:
            try:
                coverage.preflight(arch)
                seen[arch] = None
            except coverage.CoverageError as error:
                seen[arch] = str(error)
        if seen[arch]:
            pytest.skip(f"no {arch} toolchain here: {seen[arch]}")

    return check


def opened(arch, label, layout, count):
    """The gene space of a library opened with ``count`` helpers, as a build opens it."""
    from kintsugi.advisor.zeroshot import synth

    search = synth.Synthesis(arch, label, layout, progress=lambda _message: None)
    search.choose_mode()
    pool = helpers.HelperPool(count) if count else None
    try:
        if pool is not None:
            search.oracle.use_helpers(pool)
            search.helpers = pool
        record = search.open_space()
    finally:
        report = pool.close() if pool else None
    found = outcome(search.space, search.oracle)
    assert json.loads(found["record"]) == json.loads(json.dumps(record, default=str))
    return search, found, report


SUBTILE = ("subtile", True)


# On gfx950 fp16 TN the subtile implementation is fragile (its kernel of the 16-deep instruction
# does not assemble) and is taken on another instruction shape beside Stream-K. On gfx950 fp64
# two values are taken beside another feature. gfx1201 fp32 has vector kernels, nothing beside.
@pytest.mark.slow
@needs_scorer
@pytest.mark.parametrize(
    "arch, label, layout, mode, beside, fragile",
    [
        ("gfx950", "f16->f16/f32", "TN", "mi", {SUBTILE}, {SUBTILE}),
        ("gfx950", "f64->f64/f64", "NN", "mi", {("dtl", 2), ("ldstr", True)}, set()),
        ("gfx1201", "f32->f32/f32", "NT", "mac", set(), set()),
    ],
)
def test_a_gene_space_opens_the_same_with_helpers(
    ready, monkeypatch, arch, label, layout, mode, beside, fragile
):
    ready(arch)
    plain, expected, _ = opened(arch, label, layout, 0)
    assert plain.mode == mode and set(plain.space.companions) == beside
    assert plain.space.fragile == fragile and plain.oracle.derived > 400
    maps = mapped(monkeypatch)
    shared, found, report = opened(arch, label, layout, 2)
    assert report["clean"] and report["failed"] is None and len(report["helpers"]) == 2
    same(found, expected)
    assert any(c.legal and c.solution is None for c in shared.oracle.cache.values())
    # the assembler ran in the helpers too, and gave the census the same words
    kernels = assembled(maps)
    assert kernels and sum(map(len, kernels)) > 8
    assert len(derived(maps)) < 200


def built(out, arch, label, layout, count):
    """One small library built under a guard, with ``count`` helpers under the same guard.

    Returns what must not depend on ``count`` (as ``test_helpers._library``, for any
    architecture). That is its record without times, paths, audits and solution UIDs, and
    its logic file with the UIDs masked."""
    from kintsugi.advisor.zeroshot import synth

    out.mkdir()
    active = guard.LibraryFree(allowed_roots=[out], log_path=out / "audit" / "library.json")
    pool = helpers.HelperPool(count, guard=active) if count else None
    with pool or contextlib.nullcontext(), active:
        record = synth.synthesize(
            arch,
            label,
            layout,
            out,
            progress=lambda _message: None,
            helpers=pool,
            generations=2,
            offspring=8,
            limits={"extra_rounds": 0},
        )
    assert not active.violations and record["outcome"] == "built", record.get("loader_check")
    if pool is not None:
        summary = {"file": str(active.log_path), "violations": 0, "clean": True}
        audit = helpers.fold(summary, pool.report())
        assert audit["clean"] and len(audit["helpers"]) == count
        assert helpers.unaccounted(audit) is None
    uids = [kernel.pop("solution_uid") for kernel in record["kernels"]]
    assert freeze._solution_uids(record["logic_file"]) == uids and len(set(uids)) == len(uids)
    text = Path(record["logic_file"]).read_text()
    for uid in uids:
        assert text.count(str(uid)) == 1
        text = text.replace(str(uid), "UID")
    for volatile in ("elapsed_s", "logic_file"):
        record.pop(volatile)
    record["timing"] = stage_facts(record["timing"])
    record["loader_check"].pop("sha256")  # covers the solution UIDs
    record["build_check"].pop("tail")  # the checker's progress bar prints a rate
    return json.loads(json.dumps(record, default=str).replace(str(out), "OUT")), text


@pytest.mark.slow
@needs_scorer
def test_a_library_with_a_fragile_value_is_the_same_with_helpers(ready, tmp_path, monkeypatch):
    """The whole record of a library whose probe finds a fragile value taken beside
    companions. The floor of its size domain is in it, and that reads the kernels the oracle
    derived in the order of its cache, the probe's among them. Each candidate that carries
    the fragile value is assembled, by the library's process alone or in batches."""
    from kintsugi.advisor.zeroshot import synth

    ready("gfx950")
    full = synth.seed_genomes
    monkeypatch.setattr(synth, "seed_genomes", lambda mode: full(mode)[::48])  # a short search
    plain, plain_logic = built(tmp_path / "plain", "gfx950", "f16->f16/f32", "TN", 0)
    maps, wanted = mapped(monkeypatch), assembling(monkeypatch)
    shared, shared_logic = built(tmp_path / "shared", "gfx950", "f16->f16/f32", "TN", 2)
    subtile = plain["search_space"]["parameters"]["subtile"]
    assert subtile["probe"]["True"]["beside"] == {"mi": [16, 16, 32, 1], "sk": 3}
    assert subtile["searched"] and True in subtile["domain"]
    stages = {stage["stage"]: stage for stage in plain["timing"]["stages"]}
    assert stages["sizes"]["derivations"] > 400
    assert plain["selection_check"]["domain"] and assembled(maps) and sum(map(len, wanted)) > 8
    differ = sorted(key for key in set(plain) | set(shared) if plain.get(key) != shared.get(key))
    assert not differ
    assert shared_logic == plain_logic
