# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Coupled multivariate TPE + local trust-region search tests."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ck_search import (  # noqa: E402
    Observation,
    Param,
    SearchSpace,
    Status,
    TablePrior,
    make_strategy,
)
from ck_search.surrogate import TPE  # noqa: E402


def _coupled_space():
    records = [
        {"pipeline": p, "tile_k": tk, "tile_m": tm, "pad": pad}
        for p, tk, tm, pad in itertools.product(
            ("mem", "compv3", "compv4"),
            (32, 64, 128),
            (64, 128, 256),
            (False, True),
        )
    ]
    return SearchSpace.from_configs(records, name="coupled_toy")


def _coupled_latency(rec):
    # Anti-diagonal coupling between pipeline and tile_k:
    # (compv4, 128) is global optimum (0.10 ms); (mem, 32) is second best (0.14 ms);
    # the cross-product chimera (compv4, 32) is pathological (2.50 ms).
    p, tk, tm = rec["pipeline"], rec["tile_k"], rec["tile_m"]
    if p == "compv4" and tk == 128:
        base = 0.10 + 0.01 * abs(tm - 128) / 64.0
    elif p == "mem" and tk == 32:
        base = 0.14 + 0.01 * abs(tm - 128) / 64.0
    elif p == "compv4" and tk == 32:
        base = 2.50
    elif p == "mem" and tk == 128:
        base = 2.20
    else:
        base = 0.45 + 0.02 * abs(tm - 128) / 64.0
    return base + (0.005 if rec["pad"] else 0.0)


def _settle(strategy, trials):
    for t in trials:
        rec = strategy.space.decode(t.genome)
        val = _coupled_latency(rec)
        strategy.tell([Observation(t, strategy.space.key(t.genome), Status.OK, value=val)])


CHIMERA_OBS = [
    ({"pipeline": "compv4", "tile_k": 128, "tile_m": 256, "pad": True}, 0.10),
    ({"pipeline": "compv4", "tile_k": 128, "tile_m": 64, "pad": False}, 0.11),
    ({"pipeline": "mem", "tile_k": 32, "tile_m": 64, "pad": False}, 0.12),
    ({"pipeline": "mem", "tile_k": 32, "tile_m": 256, "pad": True}, 0.125),
    ({"pipeline": "compv3", "tile_k": 64, "tile_m": 64, "pad": False}, 0.60),
    ({"pipeline": "compv3", "tile_k": 128, "tile_m": 64, "pad": True}, 0.70),
    ({"pipeline": "compv3", "tile_k": 128, "tile_m": 128, "pad": False}, 0.75),
    ({"pipeline": "mem", "tile_k": 64, "tile_m": 128, "pad": False}, 0.80),
    ({"pipeline": "mem", "tile_k": 128, "tile_m": 64, "pad": False}, 2.20),
    ({"pipeline": "mem", "tile_k": 128, "tile_m": 256, "pad": True}, 2.25),
]


def _pick_after_chimera_obs(name, options):
    """(pipeline, tile_k) of the first model pick after CHIMERA_OBS."""
    space = _coupled_space()
    strat = make_strategy(name, space, seed=1, options=options,
                          warm_records=[rec for rec, _ in CHIMERA_OBS])
    asked = strat.ask(len(CHIMERA_OBS))
    assert len(asked) == len(CHIMERA_OBS)
    for t, (_rec, ms) in zip(asked, CHIMERA_OBS):
        strat.tell([Observation(t, space.key(t.genome), Status.OK, value=ms)])
    if strat._startup:  # coupled_tpe's single stratified anchor
        _settle(strat, strat.ask(len(strat._startup)))
    pick = space.decode(strat.ask(1)[0].genome)
    return pick["pipeline"], pick["tile_k"]


def test_coupled_kde_avoids_univariate_chimera_trap():
    pick = _pick_after_chimera_obs(
        "coupled_tpe", {"n_startup": 1, "tr_budget": 0, "kappa": 0.5})
    assert pick in (("compv4", 128), ("mem", 32))


def test_contrast_listed_tpe_combines_marginals_into_the_chimera():
    # The failure mode coupled_tpe addresses, not a property listed TPE must
    # keep: its decoupled marginals (compv4, tile_k=32) give the chimera.
    pick = _pick_after_chimera_obs("tpe", {"candidate_pool": "listed", "n_startup": 1})
    assert pick == ("compv4", 32)


def test_pending_batch_repulsion_stays_local_without_pipeline_poisoning():
    space = _coupled_space()
    seeded_obs = [
        ({"pipeline": "compv4", "tile_k": 128, "tile_m": 64, "pad": False}, 0.10),
        ({"pipeline": "compv4", "tile_k": 128, "tile_m": 256, "pad": True}, 0.11),
        ({"pipeline": "mem", "tile_k": 64, "tile_m": 64, "pad": False}, 0.80),
        ({"pipeline": "mem", "tile_k": 32, "tile_m": 128, "pad": True}, 0.90),
        ({"pipeline": "compv3", "tile_k": 64, "tile_m": 128, "pad": False}, 1.10),
        ({"pipeline": "compv3", "tile_k": 32, "tile_m": 256, "pad": False}, 1.20),
    ]
    strat = make_strategy("coupled_tpe", space, seed=7,
                          warm_records=[r for r, _ in seeded_obs],
                          options={"n_startup": 1, "tr_budget": 0, "kappa": 0.5})
    asked = strat.ask(len(seeded_obs))
    for t, (_rec, ms) in zip(asked, seeded_obs):
        strat.tell([Observation(t, space.key(t.genome), Status.OK, value=ms)])
    if strat._startup:
        _settle(strat, strat.ask(len(strat._startup)))
    batch = strat.ask(3)
    assert len({space.key(t.genome) for t in batch}) == 3
    decoded = [space.decode(t.genome) for t in batch]
    assert sum(d["pipeline"] == "compv4" and d["tile_k"] == 128 for d in decoded) >= 2


def test_checkpoint_round_trip_matches_continuous_run_with_pending_and_tr_state():
    space = _coupled_space()
    a = make_strategy("coupled_tpe", space, seed=11, options={"n_startup": 4})
    _settle(a, a.ask(4))
    _settle(a, a.ask(4))
    pending = a.ask(3)

    b = make_strategy("coupled_tpe", space, seed=999, options={"n_startup": 4})
    payload = json.loads(json.dumps(a.state_dict(), allow_nan=False))
    b.load_state_dict(payload)

    _settle(a, pending)
    _settle(b, pending)
    for _ in range(5):
        ta, tb = a.ask(3), b.ask(3)
        assert ta == tb
        _settle(a, ta)
        _settle(b, tb)
    assert a.state_dict() == b.state_dict()
    with pytest.raises(ValueError, match="state for strategy"):
        TPE(space).load_state_dict(a.state_dict())


def test_warm_seeds_trim_redundant_blind_startup_and_use_trust_region():
    space = _coupled_space()
    recs = [space.decode(g) for g in space.listed()[:5]]
    strat = make_strategy("coupled_tpe", space, seed=2, warm_records=recs)
    first_six = strat.ask(6)
    assert [space.decode(t.genome) for t in first_six[:5]] == recs
    _settle(strat, first_six)
    # 7th trial is already model/trust-region guided rather than 4 more random probes
    assert strat._startup == []
    nxt = strat.ask(2)
    assert len(nxt) == 2


def test_trust_region_probes_a_neighbour_of_the_incumbent():
    space = _coupled_space()
    strat = make_strategy("coupled_tpe", space, seed=4,
                          options={"n_startup": 4, "tr_budget": 2, "combo_knobs": 0})
    _settle(strat, strat.ask(4))
    assert strat._startup == []
    best = min(strat.history, key=strat.history.get)
    neighbours = {space.key(m) for m in space.moves(strat.genomes[best], ordinal_radius=1)}
    (t,) = strat.ask(1)
    assert space.key(t.genome) in neighbours
    assert strat._tr_probes == {best: 1}


def test_large_catalog_pool_is_unseen_deterministic_and_resumable():
    # 54 listed configs > max_catalog: the Gumbel top-k pool, not the full catalog.
    space = _coupled_space()
    options = {"n_startup": 4, "tr_budget": 0, "max_catalog": 8}

    def run(strategy, rounds):
        out = []
        for _ in range(rounds):
            asked = strategy.ask(3)
            _settle(strategy, asked)
            out += asked
        return out

    a, b = (make_strategy("coupled_tpe", space, seed=3, options=options) for _ in range(2))
    trials = run(a, 6)
    keys = [space.key(t.genome) for t in trials]
    assert len(set(keys)) == len(keys) == 18
    assert run(b, 6) == trials
    c = make_strategy("coupled_tpe", space, seed=999, options=options)
    c.load_state_dict(json.loads(json.dumps(a.state_dict(), allow_nan=False)))
    assert run(c, 3) == run(a, 3)


def test_prior_puts_its_best_config_in_the_startup():
    space = SearchSpace([
        Param.boolean("use_tdm"),
        Param.ordinal("stages", [1, 2, 4], gate="use_tdm"),
        Param.categorical("pipe", ["a", "b", "c"]),
    ])
    prior = TablePrior({"True:4:c": 0.01},
                       lambda r: f"{r['use_tdm']}:{r.get('stages', 0)}:{r['pipe']}")
    strat = make_strategy("coupled_tpe", space, seed=5, prior=prior, options={"n_startup": 3})
    first = space.decode(strat.ask(1)[0].genome)
    assert (first["use_tdm"], first["stages"], first["pipe"]) == (True, 4, "c")


def test_prior_gated_space_and_exhaustion():
    # Gated conditional space (unlisted) + prior
    space = SearchSpace([
        Param.boolean("use_tdm"),
        Param.ordinal("stages", [1, 2, 4], gate="use_tdm"),
        Param.categorical("pipe", ["a", "b", "c"]),
    ])
    prior = TablePrior({"True:4:c": 0.01},
                       lambda r: f"{r['use_tdm']}:{r.get('stages', 0)}:{r['pipe']}")
    strat = make_strategy("coupled_tpe", space, seed=5, prior=prior,
                          options={"n_startup": 3, "prior_weight": 50.0})

    seen = set()
    while True:
        asked = strat.ask(4)
        if not asked:
            break
        for t in asked:
            k = space.key(t.genome)
            assert k not in seen
            seen.add(k)
            cfg = space.decode(t.genome)
            fail = cfg["pipe"] == "a" and not cfg["use_tdm"]
            strat.tell([Observation(
                t, k, Status.COMPILE_ERROR if fail else Status.OK,
                value=float("inf") if fail else 1.0,
            )])
    assert strat.done and not strat.pending
    assert len(seen) == 12  # 3 pipes * (1 when False + 3 stages when True) = 12


@pytest.mark.parametrize("options, match", [
    ({"gamma": 0.0}, "gamma"),
    ({"kappa": -1.0}, "kappa"),
    ({"tr_budget": -1}, "tr_budget"),
    ({"combo_knobs": -1}, "combo_knobs"),
    ({"max_catalog": 0}, "max_catalog"),
])
def test_invalid_coupled_tpe_options_rejected(options, match):
    with pytest.raises(ValueError, match=match):
        make_strategy("coupled_tpe", _coupled_space(), options=options)
