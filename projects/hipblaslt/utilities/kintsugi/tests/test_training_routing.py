# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The training replay of a library routed by arithmetic-intensity bands, on the CPU with fakes.

A vector (MAC) library may carry one arithmetic-intensity band per kernel. The emitted kernels
admit a size only inside their band, so the replay that certifies the training sizes has to
dispatch by the bands as well.

The replay's pick is the scorer's. The cases run twice, once with a stand-in pick, without the
generator or a scorer, and once with ``RuntimeScorer.picks`` over kernels TensileLite derived.
"""

import copy
import types

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import select, shapes, synth

from . import pick_cases
from .advisor_cases import needs_generator
from .pick_cases import needs_scorer

CUS = 304
REGIME = "balanced/compute/saturated"
# Cubes of these sides. The arithmetic intensity grows with the side.
LOW, HIGH = (8, 16, 32, 64), (128, 256, 512, 1024)
SPLIT = 100  # between the low and the high sides
# Kernel rows. The shortlist leaves row 0 out, so a row is not its position in the shortlist.
WIDE, SMALL = 1, 2
SHORTLIST = [WIDE, SMALL]


def _sizes(sides, stratum="sobol"):
    return [
        {"m": side, "n": side, "k": side, "batch": 1, "stratum": stratum, "regime": REGIME}
        for side in sides
    ]


def _kernel(tile, depth, low):
    """A vector kernel that is efficient at the low sides (``low``) or at the high ones."""
    state = {"MacroTile0": tile, "MacroTile1": tile, "DepthU": depth}
    return types.SimpleNamespace(state=state, low=low)


def _model(kernels, sizes):
    """``Synthesis._utility`` of the fake kernels, with no Origami score and every size admitted."""
    utility = np.array(
        [
            [1.0 if kernel.low == (size["m"] < SPLIT) else 0.4 for size in sizes]
            for kernel in kernels
        ]
    )
    return np.full(utility.shape, np.inf), np.ones(utility.shape, dtype=bool), utility


def _picks(search):
    """A stand-in for the scorer's pick, in the order ``rank_configs`` lists kernels. Scored
    ones come first by latency (``search.lat`` at the training sizes), then the unscored by
    descending tile arithmetic intensity. The pick is the first member the size admits."""

    def intensity(state):
        m, n, k = state["MacroTile0"], state["MacroTile1"], state["DepthU"]
        return 2 * m * n * k / (m * k + n * k + m * n)

    def picks(solutions, shapes, admitted, members=None):
        members = range(len(solutions)) if members is None else list(members)
        scored = search.lat[SHORTLIST] if len(shapes) == search.lat.shape[1] else None
        out = []
        for x in range(len(shapes)):
            order = sorted(
                members,
                key=lambda row: (
                    np.inf if scored is None else scored[row, x],
                    -intensity(solutions[row]),
                ),
            )
            out.append(next((row for row in order if admitted[row][x]), -1))
        return np.array(out)

    return picks


def _search():
    """A vector-kernel Synthesis without TensileLite or a scorer, scored on the training sizes.

    The wide kernel has the higher tile intensity, so without bands the runtime's fallback order
    launches it wherever it is admitted.
    """
    search = object.__new__(synth.Synthesis)
    search.types = models.Types("S", "S", "S", "S")
    search.scorer = types.SimpleNamespace(compute_units=CUS, picks=_picks(search))
    kernels = [_kernel(64, 16, True), _kernel(128, 32, False), _kernel(32, 8, True)]
    return _scored(search, kernels, _sizes(LOW + HIGH))


def _scored(search, kernels, train):
    """``search`` as a vector-kernel synthesis of ``kernels``, scored on ``train`` by ``_model``."""
    search.mode = "mac"
    search.limits = dict(synth.DEFAULT_LIMITS)
    search.kernels = kernels
    search.train = train
    search.unseen, search.final_test = [], []
    search.routing = _sizes((12, 24, 48, 192, 384, 768), "routing")
    search.lat, search.adm, search.util = _model(search.kernels, search.train)
    search._utility = _model
    search.bands = {}
    search._routing_cache = (None, None)
    search._fallback_local = []
    search.last_unserved = search.last_missing_scores = 0
    search.last_unscored = np.zeros(0, dtype=bool)
    search.can = search.helpers = None
    return search


def _tile_intensity(state):
    m, n, k = state["MacroTile0"], state["MacroTile1"], state["DepthU"]
    return 2 * m * n * k / (m * k + n * k + m * n)


def _real(base, states, low):
    """A copy of the synthesis ``base`` (its oracle, problem type and ``RuntimeScorer``) over
    the stored kernels ``states``; ``low`` says which are efficient at the low sides."""
    search = copy.copy(base)
    search.observed, search._last_launchable = {}, None
    return search, [
        types.SimpleNamespace(state=state, low=flag) for state, flag in zip(states, low)
    ]


def _real_search():
    """``_search`` with the runtime's own pick, over vector kernels TensileLite derived and
    ranked by ``RuntimeScorer.picks``. Origami rejects a vector kernel above M = 2, so the order
    at the training and routing sizes is its fallback one, by tile intensity."""
    base = pick_cases.synthesis(pick_cases.DEVICES[0], "f32->f32/f32", "NT")
    assert base.mode == "mac"
    derived = base.oracle.derive_many(base.params(synth.seed_genomes("mac")[::40], None))
    states = {}
    for certificate in derived:
        if certificate.legal:
            states.setdefault(_tile_intensity(certificate.state), base._stored(certificate))
    ranked = sorted(states)
    assert len(ranked) >= 3, ranked
    # The rows are a kernel the shortlist leaves out, the wide kernel and the small one.
    chosen = [states[ranked[len(ranked) // 2]], states[ranked[-1]], states[ranked[0]]]
    search, kernels = _real(base, chosen, (True, False, True))
    search = _scored(search, kernels, _sizes(LOW + HIGH))
    shortlist = search.stored(SHORTLIST)
    for size in shapes.to_problems(search.train + search.routing):
        found = [search.scorer.probe(kernel, size)["status"] for kernel in shortlist]
        assert found == ["rejected"] * 2, (size, found)
        assert search.scorer.native_order(shortlist, size) == [0, 1], size
    return search


def _edge(search):
    """An intensity between the low and the high training sizes."""
    low, high = search.intensity(_sizes((LOW[-1], HIGH[0])))
    return float(np.sqrt(low * high))


def _train_summary(search, f, servable):
    return select.stats(f[servable], [s["regime"] for s, ok in zip(search.train, servable) if ok])


def _verdict(search, train):
    clean = select.stats(np.ones(len(search.train)), [REGIME] * len(search.train))
    return select.certificate_verdict(
        train=train, unseen=clean, limits=search.limits, uncovered={}, sizes_above_limit=0
    )


def test_the_training_replay_dispatches_by_the_routing_bands():
    search = _search()
    edge = _edge(search)
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    f, servable, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    # Positions in the shortlist. Each size goes to its band's kernel, the best one there.
    assert picks.tolist() == [1] * len(LOW) + [0] * len(HIGH)
    assert servable.all() and f.tolist() == [1.0] * len(search.train)
    assert search.adm.all()  # the bands narrow the replay's copy, not the stored admission
    # Without the band mask the replay would launch the wide kernel at every size (loss 0.6 at
    # the low ones) and fail a certificate that the emitted library meets.
    assert _verdict(search, _train_summary(search, f, servable))["passes"]


def test_without_bands_the_training_replay_keeps_the_fallback_order():
    search = _search()
    f, servable, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [0] * len(search.train)
    assert f.tolist() == [0.4] * len(LOW) + [1.0] * len(HIGH)
    verdict = _verdict(search, _train_summary(search, f, servable))
    assert not verdict["passes"] and any(r.startswith("train sizes: ") for r in verdict["reasons"])


def test_a_training_size_refused_by_its_band_kernel_is_served_by_nothing():
    search = _search()
    edge = _edge(search)
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    # The wide kernel is the best one everywhere, and the small kernel's size predicates refuse
    # the first size. The runtime finds no kernel there, since the wide one is out of its band.
    search.util[WIDE, :] = 1.0
    search.util[SMALL, :] = 0.98
    search.adm[SMALL, 0] = False
    search.util[SMALL, 0] = 0.0
    f, servable, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [-1] + [1] * (len(LOW) - 1) + [0] * len(HIGH)
    assert servable.all() and f[0] == 0.0
    assert f[1 : len(LOW)].tolist() == [0.98] * (len(LOW) - 1)
    # Without the band mask the replay would launch the wide kernel everywhere at loss 0 and pass.
    verdict = _verdict(search, _train_summary(search, f, servable))
    assert not verdict["passes"] and any(r.startswith("train sizes: ") for r in verdict["reasons"])


def test_a_model_score_does_not_route_a_size_out_of_its_band():
    search = _search()
    edge = _edge(search)
    # Origami scores the small kernel at the last size, so the runtime ranks it first there.
    search.lat[SMALL, -1] = 5.0
    _, _, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [0] * (len(search.train) - 1) + [1]
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    _, _, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [1] * len(LOW) + [0] * len(HIGH)


def test_the_rows_may_come_in_any_order_and_as_an_iterator():
    search = _search()
    edge = _edge(search)
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    f, servable, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    for rows in ([SMALL, WIDE], iter((WIDE, SMALL)), (row for row in (SMALL, WIDE))):
        again = search.dispatched_train(rows, SHORTLIST)
        assert again[2].tolist() == picks.tolist()
        assert again[0].tolist() == f.tolist() and again[1].tolist() == servable.tolist()


def test_the_training_replay_agrees_with_the_replay_of_other_sizes():
    search = _search()
    edge = _edge(search)
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    search.util[SMALL, len(LOW) :] = 0.7
    search.adm[SMALL, 1] = False
    search.util[SMALL, 1] = 0.0
    stored = (search.lat[SHORTLIST], search.adm[SHORTLIST], search.util[SHORTLIST])
    search._utility = lambda certificates, sizes: stored
    f, servable, _ = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    loss, servable_again, _, _ = search.loss_on(search.train, [WIDE, SMALL], SHORTLIST)
    assert servable.tolist() == servable_again.tolist() == [True] * len(search.train)
    assert (1.0 - f).tolist() == loss.tolist()
    assert search.last_unserved == 1 and f[1] == 0.0


def test_a_round_certifies_the_training_loss_of_the_routing_it_chose():
    search = _search()
    choice = search.choose(SHORTLIST)
    # The fallback order launches the wide kernel everywhere; two bands serve both halves.
    assert choice["refine"][-1]["used"] is True
    assert sorted(search.bands) == sorted(choice["rows"]) == SHORTLIST
    assert search.bands[SMALL][0] == -1 and search.bands[WIDE][1] == -1
    assert search.bands[SMALL][1] == search.bands[WIDE][0] > 0
    f, servable, _ = search.dispatched_train(choice["rows"], SHORTLIST)
    train = _train_summary(search, f, servable)
    assert train["all"] == choice["train_loss"]["all"]
    assert train["all"]["worst"] == 0.0
    assert _verdict(search, train)["passes"]


# --- the same cases with the runtime's own pick ------------------------------------------------

SCENARIOS = (
    test_the_training_replay_dispatches_by_the_routing_bands,
    test_without_bands_the_training_replay_keeps_the_fallback_order,
    test_a_training_size_refused_by_its_band_kernel_is_served_by_nothing,
    test_the_rows_may_come_in_any_order_and_as_an_iterator,
    test_the_training_replay_agrees_with_the_replay_of_other_sizes,
    test_a_round_certifies_the_training_loss_of_the_routing_it_chose,
)


@needs_generator
@needs_scorer
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.__name__)
def test_the_replay_dispatches_the_same_with_the_runtime_scorers_pick(scenario, monkeypatch):
    """Each case above, unchanged, over derived kernels and ``RuntimeScorer.picks``."""
    built = []

    def search():
        built.append(_real_search())
        return built[-1]

    monkeypatch.setitem(globals(), "_search", search)
    scenario()
    assert built and all(type(found.scorer).__name__ == "RuntimeScorer" for found in built)


@needs_generator
@needs_scorer
def test_a_score_of_the_runtime_scorer_does_not_route_a_size_out_of_its_band():
    """The scored case with the runtime's own order. Origami scores a kernel at every size or
    at none, except one that loads B non-temporally, which it scores only at a size with few
    rows, many columns and K a multiple of 64 FP16 elements. The small kernel is such a
    kernel and the wide one never fits in LDS, so the small one is scored at the last size
    alone and ranks first there, as in the stand-in case."""
    arch = pick_cases.DEVICES[0]
    base = pick_cases.synthesis(arch)
    states = [
        pick_cases.kernel(arch, 0, (64, 64, 64)),
        pick_cases.kernel(arch, 1, (1024, 1024, 64)),
        # non-temporal loads of B, by the hint the device's assembler has for them
        pick_cases.kernel(arch, 2, (64, 64, 64), NonTemporalB=4, TemporalHintB=1),
    ]
    search, kernels = _real(base, states, (True, False, True))
    train = _sizes(LOW + HIGH[:-1]) + [dict(_sizes([64])[0], n=1024, k=1024)]
    search = _scored(search, kernels, train)
    latency, _ = search.scorer.matrix(search.stored(SHORTLIST), shapes.to_problems(train))
    assert np.isinf(latency[0]).all(), latency[0].tolist()
    assert np.isinf(latency[1, :-1]).all() and np.isfinite(latency[1, -1]), latency[1].tolist()
    edge = _edge(search)
    assert search.intensity(train[-1:])[0] > edge  # the last size lies in the wide kernel's band
    _, _, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [0] * (len(search.train) - 1) + [1]
    search.bands = {SMALL: (-1, edge), WIDE: (edge, -1)}
    _, _, picks = search.dispatched_train([WIDE, SMALL], SHORTLIST)
    assert picks.tolist() == [1] * len(LOW) + [0] * len(HIGH)
