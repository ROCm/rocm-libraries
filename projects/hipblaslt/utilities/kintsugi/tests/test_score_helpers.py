# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Scoring on a library's helper processes gives the same arrays, launchable pairs, observed
sizes, refusal, launch and call counts and records with any number of helpers. The tests also
cover what a dead or failing helper does. The helpers are real spawned processes; the scorer
is a stub, and Origami's where it is available. Nothing here tests what a kernel computes."""

import copy
import json
import re
import types
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor.zeroshot import guard, helpers, score_helpers, shapes

from . import pick_cases
from . import score_cases as cases
from .advisor_cases import needs_generator
from .parallel_harness import stage_facts
from .test_zeroshot import needs_scorer

ARCH = "gfx1201"
TILES = [1, 9, 2, 14, 3, 6, 20, 5, 11, 4, 8, 17, 0, 13, 7, 12, 10, 15, 16, 19, 18, 21, 22]


@pytest.fixture
def every_request(monkeypatch):
    """Split every request, in blocks of about forty pairs."""
    monkeypatch.setattr(score_helpers, "SPLIT_PAIRS", 0)
    monkeypatch.setattr(score_helpers, "SPLIT_SIZES", 0)
    monkeypatch.setattr(score_helpers, "MIN_BLOCK_PAIRS", 40)


def requests():
    """Kernels and sizes of successive requests with new kernels, new sizes and one kernel alone."""
    kernels = cases.kernels(TILES)
    return [
        (kernels, cases.sizes(37)),
        (kernels[5:], cases.sizes(11, offset=4)),
        (kernels[::-1], cases.sizes(37)),
        (kernels[:1], cases.sizes(90)),
    ]


def scored(synthesis):
    """What scoring leaves behind. That is every request's arrays and launchable pairs, then
    the refusal counts in the order their reasons first appeared, the launch counts, the
    sizes seen in their order and the scorer's call count."""
    arrays = []
    for kernels, sizes in requests():
        found = synthesis._utility(kernels, sizes)
        arrays.append((*found, synthesis._launchable(found[1])))
    kept = (
        list(synthesis.refusals.items()),
        dict(synthesis.launch["kernel_sizes"]),
        list(synthesis.observed),
        synthesis.scorer.calls,
    )
    return arrays, kept


def same_arrays(left, right):
    return len(left) == len(right) and all(
        a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
        for a, b in zip(left, right)
    )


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


# --- the same results for any number of helpers ----------------------------------------------


@pytest.mark.parametrize("count", (1, 2, 4))
def test_scoring_is_the_same_with_any_number_of_helpers(count, every_request, monkeypatch):
    expected, kept = scored(cases.StubSynthesis())
    assert len(kept[0]) > 4 and kept[1]["refused"] > 20 and len(kept[2]) > 90
    assert np.isinf(expected[0][0]).any() and (expected[0][1] & ~expected[0][3]).any()

    blocks = mapped(monkeypatch)
    pool = helpers.HelperPool(count)
    try:
        shared = cases.StubSynthesis(pool)
        found, found_kept = scored(shared)
    finally:
        report = pool.close()
    assert report["clean"] and len(report["helpers"]) == count
    assert all(same_arrays(a, b) for a, b in zip(found, expected))
    assert found_kept == kept  # counts, and the order reasons and sizes first appeared in
    assert shared.helpers is pool
    # three requests went to the helpers in blocks; the single kernel stayed in this process
    assert [name for name, _ in blocks] == ["score"] * 3
    assert all(len(arguments) > 4 for _, arguments in blocks)


def test_undecided_selection_clauses_are_counted_the_same_with_helpers(every_request):
    """What the selection filter could not decide is a count like the others. Each validation
    request adds it to the scorer's, summed over the request's blocks with the clauses in the
    order they first appeared, as it does without helpers."""
    kernels, sizes = cases.kernels(TILES), cases.sizes(90)
    # Three requests that hold every kernel once; the last is one kernel, scored in this process.
    shortlists = range(5), range(5, 22), [22]
    plain = cases.UndecidedSynthesis()
    plain.kernels, plain.routing = kernels, sizes
    efficiency = [plain.routing_efficiency(shortlist) for shortlist in shortlists]
    counted = list(plain.scorer.undecided.items())
    assert [clause for clause, _ in counted] == ["clause 1", "clause 0", "clause 2"]
    assert all(count > 100 for _, count in counted)
    # Counted by hand, not by scoring. 16 of the 90 sizes have K a multiple of five, and 8, 8
    # and 7 of the 23 tiles leave the remainders 1, 0 and 2. No request alone reaches 100.
    assert counted == [("clause 1", 128), ("clause 0", 128), ("clause 2", 112)]
    pool = helpers.HelperPool(2)
    try:
        shared = cases.UndecidedSynthesis(pool)
        shared.kernels, shared.routing = kernels, sizes
        found = [shared.routing_efficiency(shortlist) for shortlist in shortlists]
    finally:
        report = pool.close()
    assert report["clean"] and list(shared.scorer.undecided.items()) == counted
    # The pool starts its helpers for the first request it scores in blocks, and each request
    # returns the same as without them.
    assert len(report["helpers"]) == 2 and all(map(same_arrays, found, efficiency))


def test_blocks_are_whole_kernels_in_order(every_request, monkeypatch):
    blocks = mapped(monkeypatch)
    pool = helpers.HelperPool(2)
    try:
        cases.StubSynthesis(pool)._utility(cases.kernels(TILES), cases.sizes(37))
    finally:
        pool.close()
    ((_, rows),) = blocks
    assert rows[0][0] == 0 and rows[-1][1] >= len(TILES)
    assert all(end == start for (_, end), (start, _) in zip(rows, rows[1:]))
    assert all(type(part) is int for row in rows for part in row)


@pytest.mark.parametrize("rows, columns, workers", [(832, 800, 8), (22, 800, 2), (3, 9000, 4)])
def test_a_block_is_bounded_and_leaves_every_worker_several(rows, columns, workers):
    size = score_helpers.block_rows(rows, columns, workers)
    assert 1 <= size <= rows
    assert size == 1 or size * columns <= 1.5 * score_helpers.BLOCK_PAIRS
    if rows * columns >= 8 * workers * score_helpers.MIN_BLOCK_PAIRS and rows >= 8 * workers:
        assert -(-rows // size) >= 2 * workers


def test_small_requests_and_a_library_without_helpers_score_in_process(monkeypatch):
    def refuse(*_arguments, **_named):
        raise AssertionError("a small request reached the helpers")

    monkeypatch.setattr(score_helpers, "blocks", refuse)
    kernels, sizes = cases.kernels(TILES), cases.sizes(37)
    assert len(kernels) * len(sizes) < score_helpers.SPLIT_PAIRS
    expected = cases.StubSynthesis()._utility(kernels, sizes)
    pool = helpers.HelperPool(1)
    try:
        assert same_arrays(cases.StubSynthesis(pool)._utility(kernels, sizes), expected)
        assert pool.report()["helpers"] == []  # no helper was started
    finally:
        assert pool.close()["clean"]
    monkeypatch.setattr(score_helpers, "SPLIT_PAIRS", 0)
    assert not score_helpers.split(cases.StubSynthesis(), kernels, sizes)
    assert not score_helpers.split(cases.StubSynthesis(pool), kernels[:1], sizes)
    # many kernels at a few sizes, where sending every kernel's state would cost more than it saves
    narrow = cases.sizes(score_helpers.SPLIT_SIZES - 1)
    assert not score_helpers.split(cases.StubSynthesis(pool), kernels * 400, narrow)
    assert score_helpers.split(cases.StubSynthesis(pool), kernels, sizes)


# --- failing closed --------------------------------------------------------------------------


@pytest.mark.parametrize("tile, message", [(cases.DIE, "died"), (cases.BOOM, "boom")])
def test_a_helper_that_dies_or_fails_while_scoring_fails_the_request(every_request, tile, message):
    pool = helpers.HelperPool(2)
    try:
        shared = cases.StubSynthesis(pool)
        before = dict(shared.refusals), dict(shared.launch["kernel_sizes"])
        with pytest.raises(helpers.HelperError, match=message):
            shared._utility(cases.kernels([tile] + TILES), cases.sizes(37))
        # no count of the failed request was kept, and the pool takes no more work
        assert (shared.refusals, shared.launch["kernel_sizes"]) == before
        assert shared.scorer.calls == 0 and shared._last_launchable is None
        assert shared.helpers is pool
        with pytest.raises(helpers.HelperError):
            shared._utility(cases.kernels(TILES), cases.sizes(37))
    finally:
        report = pool.close()
    # a helper that reported an exception still exits cleanly; a dead one does not
    assert report["clean"] is (tile == cases.BOOM)


@pytest.mark.parametrize(
    "kind, error",
    [(cases.KeepingSynthesis, helpers.HelperError), (cases.TailKeepingSynthesis, RuntimeError)],
)
def test_scoring_that_rebinds_an_attribute_fails_the_request(every_request, kind, error):
    """Rows kept on the synthesis would be those of one block. That is caught in a helper, and
    in the library's process when only its own block (the last) does it."""
    kernels = cases.kernels(TILES)
    kernels[-1].genome["last"] = True
    pool = helpers.HelperPool(2)
    try:
        shared = kind(pool)
        with pytest.raises(error, match="left last_latency"):
            shared._utility(kernels, cases.sizes(37))
        assert shared.scorer.calls == 0
    finally:
        pool.close()


def test_a_helper_that_loaded_another_scorer_module_scores_nothing(every_request):
    pool = helpers.HelperPool(2)
    try:
        shared = cases.StubSynthesis(pool, cases.ElsewhereScorer)
        before = dict(shared.refusals)
        with pytest.raises(helpers.HelperError, match="another build"):
            shared._utility(cases.kernels(TILES), cases.sizes(37))
        assert shared.refusals == before and shared.scorer.calls == 0
    finally:
        pool.close()
    view = {name: None for name in score_helpers.VIEW}
    scorer = score_helpers.recipe(cases.StubScorer("stub", {"Type": "stub"}))
    stand_in = score_helpers._stand_in(cases.StubSynthesis, view, scorer)
    assert stand_in.helpers is None and stand_in.scorer.calls == 0


# --- the MAC fallback selection --------------------------------------------------------------


# The kernels are ranked by the stub's order by tile alone, or by latencies at the scored sizes.
RANKED = ("tile", "latency")


def fallback_inputs(scored=6):
    """``(latency, admitted, efficiency)`` of 23 kernels at 60 sizes. Origami scores the
    first ``scored`` sizes and rejects every kernel at the others."""
    rng = np.random.default_rng(7)
    shape = (len(TILES), 60)
    latency = np.full(shape, np.inf)
    drawn = rng.random((shape[0], 6))
    latency[:, :scored] = drawn[:, :scored]
    admitted = rng.random(shape) < 0.4
    efficiency = np.where(admitted, rng.random(shape), 0.0)
    return latency, admitted, efficiency


def fallback(pool, ranked="tile", scored=6):
    """A fallback selection over those kernels, in several greedy steps. With ``latency`` the
    scorer ranks with the latencies, in this process and, rebuilt from its profile, in every
    helper."""
    stub = cases.StubSynthesis(pool)
    stub.kernels = cases.kernels(TILES)
    stub.train = cases.sizes(60)
    stub.lat, stub.adm, efficiency = fallback_inputs(scored)
    if ranked == "latency":
        table = {"latency": stub.lat.tolist()}
        stub.scorer = cases.ScoredScorer(stub.arch, stub.logic_type, snapshot=table)
    chosen, _, trace, served = stub.choose_fallback(list(range(len(TILES))), efficiency)
    return chosen, trace, served


def serves_the_fastest(chosen, served, latency, admitted, efficiency, tie=0.0, scored=6):
    """Whether each scored size is served by an admitted kernel of ``chosen`` with the least
    latency there (by nothing, if the set admits none). ``tie`` is the latency difference
    within which the ranking's tie-breaks, not the latency, order two kernels."""
    for x in range(scored):
        able = [k for k in chosen if admitted[k, x]]
        least = min((latency[k, x] for k in able), default=None)
        winners = [efficiency[k, x] for k in able if latency[k, x] <= least + tie]
        if served[x] not in (winners or [0.0]):
            return False
    return True


def same_trials(blocks, chosen, kernels):
    """One map per greedy step, the last one finding no kernel; each trial sent once, in
    the kernels' order."""
    assert [name for name, _ in blocks] == ["trial"] * (len(chosen) + 1)
    for step, (_, arguments) in enumerate(blocks):
        assert all(members == chosen[:step] for members, _ in arguments)
        trials = [kernel for _, candidates in arguments for kernel in candidates]
        assert trials == [k for k in range(kernels) if k not in chosen[:step]]


@pytest.mark.parametrize("ranked", RANKED)
@pytest.mark.parametrize("count", (1, 3))
def test_the_fallback_selection_is_the_same_with_trials_side_by_side(
    count, ranked, every_request, monkeypatch
):
    chosen, trace, served = fallback(None, ranked)
    assert len(chosen) > 3 and trace[-1].get("stop")
    if ranked == "latency":
        # the latencies decide what each scored size is served by
        assert serves_the_fastest(chosen, served, *fallback_inputs())
        unscored = fallback(None, ranked, scored=0)
        assert not np.array_equal(served[:6], unscored[2][:6])

    blocks = mapped(monkeypatch)
    pool = helpers.HelperPool(count)
    try:
        found = fallback(pool, ranked)
    finally:
        report = pool.close()
    assert report["clean"]
    assert found[0] == chosen and found[1] == trace and np.array_equal(found[2], served)
    same_trials(blocks, chosen, len(TILES))


@pytest.mark.parametrize("ranked", RANKED)
def test_small_steps_are_replayed_in_process(ranked, monkeypatch):
    blocks = mapped(monkeypatch)
    pool = helpers.HelperPool(1)
    try:
        assert len(TILES) * 60 < score_helpers.SPLIT_PAIRS
        found = fallback(pool, ranked)
    finally:
        assert pool.close()["helpers"] == []
    expected = fallback(None, ranked)
    assert found[:2] == expected[:2] and np.array_equal(found[2], expected[2]) and not blocks


@needs_generator
@needs_scorer
@pytest.mark.parametrize("count", (1, 3))
def test_the_runtime_scorers_fallback_selection_is_the_same_with_trials_side_by_side(
    count, every_request, monkeypatch
):
    """The selection above with ``RuntimeScorer.picks`` over stored kernels, in this process
    and by scorers the helpers rebuild. Every kernel loads B non-temporally. Origami scores
    such a kernel at a size of few rows, many columns and K a multiple of 64 FP16 elements,
    and rejects it elsewhere. Six sizes are of that kind and 54 are not."""
    rng = np.random.default_rng(7)
    tiles = [(m, n, 64) for m in (16, 32, 64, 128) for n in (16, 32, 64, 128)]
    tiles += [(m, n, 128) for m in (16, 32, 64) for n in (16, 32, 64)]
    tiles = [tiles[index] for index in rng.permutation(len(tiles))[: len(TILES)]]
    hints = {"NonTemporalB": 4, "TemporalHintB": 1}  # by either modifier of the assembler
    states = [pick_cases.kernel(ARCH, index, tile, **hints) for index, tile in enumerate(tiles)]
    scored = ((16, 128, 64), (16, 256, 128), (32, 256, 64), (32, 512, 192), (8, 64, 256))
    scored += ((24, 192, 320),)
    sizes = [{"m": m, "n": n, "k": k, "batch": 1} for m, n, k in scored] + cases.sizes(54, 1)
    shape = (len(states), len(sizes))
    admitted = rng.random(shape) < 0.4
    efficiency = np.where(admitted, rng.random(shape), 0.0)

    def select(pool):
        search = copy.copy(pick_cases.synthesis(ARCH))
        search.kernels = [types.SimpleNamespace(state=state) for state in states]
        search.train, search.adm, search.helpers = sizes, admitted, pool
        chosen, _, trace, served = search.choose_fallback(list(range(shape[0])), efficiency)
        return chosen, trace, served, search

    chosen, trace, served, search = select(None)
    assert type(search.scorer).__name__ == "RuntimeScorer"
    problems = shapes.to_problems(sizes)
    latency, reasons = search.scorer.matrix(search.stored(range(shape[0])), problems)
    assert np.isfinite(latency[:, :6]).all() and np.isinf(latency[:, 6:]).all()
    # every other pair is one Origami's model rejects, not one the scorer cannot rank
    assert reasons == {"the model rejected the launch": shape[0] * 54}
    assert len(chosen) > 1 and trace[-1].get("stop")
    # Origami takes latencies within 1e-9 cycles as tied; the matrix is in microseconds
    tie = 1e-9 / (search.scorer.profile.hardware["compute_clock_ghz"] * 1000)
    assert serves_the_fastest(chosen, served, latency, admitted, efficiency, tie)

    blocks = mapped(monkeypatch)
    pool = helpers.HelperPool(count)
    try:
        found = select(pool)
    finally:
        report = pool.close()
    assert report["clean"] and len(report["helpers"]) == count
    assert found[0] == chosen and found[1] == trace and np.array_equal(found[2], served)
    same_trials(blocks, chosen, shape[0])


# --- Origami's scorer and TensileLite's generator --------------------------------------------


@needs_generator
@needs_scorer
@pytest.mark.parametrize(
    "label, layout, mode", [("f16->f16/f32", "NN", "mi"), ("f32->f32/f32", "NT", "mac")]
)
def test_real_requests_score_the_same_under_the_library_guard(
    tmp_path, every_request, monkeypatch, label, layout, mode
):
    from kintsugi.advisor.zeroshot import synth

    monkeypatch.setattr(score_helpers, "MIN_BLOCK_PAIRS", 2_000)
    owner = guard.LibraryFree(allowed_roots=[tmp_path], log_path=tmp_path / "audit" / "a.json")
    pool = helpers.HelperPool(2, guard=owner)
    try:
        with owner:
            synthesis = synth.Synthesis(ARCH, label, layout, progress=lambda _message: None)
            assert synthesis.choose_mode()["family"] == mode
            synthesis.make_sizes()
            synthesis.add(synth.seed_genomes(mode)[::40])
            kernels = synthesis.kernels
            # sizes whose launch grid is over the host's limit, so the launch counts move
            huge = [
                {"m": 1 << 21, "n": 1 << 21, "k": 64, "batch": batch, "stratum": "huge"}
                for batch in (64, 128)
            ]
            sizes = synthesis.train + synthesis.unseen[:100] + synthesis._annotate(huge)
            assert len(kernels) > 8
            start = (
                dict(synthesis.refusals),
                dict(synthesis.launch["kernel_sizes"]),
                dict(synthesis.observed),
                synthesis.scorer.calls,
            )

            def request():
                """The request from the same start. Returns its arrays and launchable pairs,
                then the refusal and launch counts, the sizes seen and the scorer's calls."""
                synthesis.refusals, synthesis.observed = dict(start[0]), dict(start[2])
                synthesis.launch["kernel_sizes"] = dict(start[1])
                synthesis.scorer.calls = start[3]
                found = synthesis._utility(kernels, sizes)
                return (*found, synthesis._launchable(found[1])), (
                    list(synthesis.refusals.items()),
                    dict(synthesis.launch["kernel_sizes"]),
                    list(synthesis.observed),
                    synthesis.scorer.calls,
                )

            expected, kept = request()
            blocks = mapped(monkeypatch)
            synthesis.helpers = pool
            found, found_kept = request()
            assert [name for name, _ in blocks] == ["score"] and len(blocks[0][1]) > 2
    finally:
        report = pool.close()
    assert report["clean"] and not owner.violations
    assert same_arrays(found, expected) and found_kept == kept
    assert kept[1] != start[1] and len(kept[2]) >= len(start[2]) + 2
    assert kept[3] == start[3] + len(kernels) * len(sizes)


def library(out, label, layout, rounds, count):
    """One small library built with ``count`` helpers under the library's guard. Returns what
    must not depend on helpers (its record without times, paths and solution UIDs, and its
    logic file with the UIDs masked) and the closed pool's report."""
    from kintsugi.advisor.zeroshot import synth

    out.mkdir()
    owner = guard.LibraryFree(allowed_roots=[out], log_path=out / "audit" / "library.json")
    pool = helpers.HelperPool(count, guard=owner) if count else None
    try:
        with owner:
            record = synth.synthesize(
                ARCH,
                label,
                layout,
                out,
                progress=lambda _message: None,
                helpers=pool,
                generations=2,
                offspring=8,
                limits={"extra_rounds": rounds},
            )
    finally:
        report = pool.close() if pool else None
    assert not owner.violations and record["outcome"] == "built", record.get("loader_check")
    text = Path(record["logic_file"]).read_text()
    uids = [str(kernel.pop("solution_uid")) for kernel in record["kernels"]]
    # every kernel's UID is on its solution, in the record's order, before the UIDs are masked
    assert len(set(uids)) == len(uids) and re.findall(r"SolutionUID: (\S+)", text) == uids
    for volatile in ("elapsed_s", "logic_file"):
        record.pop(volatile)
    # The stage record stays, without what it measured. It keeps the stages in order, their
    # facts and the derivations and scorer calls of each.
    record["timing"] = stage_facts(record["timing"])
    record["loader_check"].pop("sha256")  # covers the solution UIDs
    record["build_check"].pop("tail")  # the checker's progress bar prints a rate
    record = json.loads(json.dumps(record, default=str).replace(str(out), "OUT"))
    return record, re.sub(r"SolutionUID: \S+", "SolutionUID: X", text), report


@pytest.mark.slow
@needs_generator
@needs_scorer
@pytest.mark.parametrize(
    "label, layout, rounds, names",
    [
        ("f16->f16/f32", "NN", 1, {"derive", "score"}),
        ("f32->f32/f32", "NT", 0, {"derive", "score", "trial"}),
    ],
)
def test_a_library_is_the_same_when_helpers_score(
    tmp_path, every_request, monkeypatch, label, layout, rounds, names
):
    from kintsugi.advisor.zeroshot import synth

    full = synth.seed_genomes
    monkeypatch.setattr(synth, "seed_genomes", lambda mode: full(mode)[::48])  # a short search
    monkeypatch.setattr(score_helpers, "MIN_BLOCK_PAIRS", 2_000)
    plain, plain_logic, _ = library(tmp_path / "plain", label, layout, rounds, 0)
    blocks = mapped(monkeypatch)
    shared, shared_logic, report = library(tmp_path / "shared", label, layout, rounds, 2)
    assert report["clean"] and len(report["helpers"]) == 2
    assert {name for name, _ in blocks} == names
    differ = sorted(key for key in set(plain) | set(shared) if plain.get(key) != shared.get(key))
    assert not differ
    assert shared_logic == plain_logic
