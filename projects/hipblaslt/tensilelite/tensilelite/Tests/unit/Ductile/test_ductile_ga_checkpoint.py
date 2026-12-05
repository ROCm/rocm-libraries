# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from itertools import product
import random

import numpy as np
import pytest

from tensilelite.ductile.algorithm import GeneticAlgorithm
from tensilelite.ductile.core import SearchSpace, Selection, Crossover, Mutation, Mating, Survival
from tensilelite.ductile.core.mating import MatingExhaustedError
from tensilelite.ductile.core.population import Individual, Population

pytestmark = pytest.mark.unit


def _build_space():
    return SearchSpace(
        {
            "DepthU": [32, 64, 128],
            "PrefetchGlobalRead": [1, 2],
            "SourceSwap": [0, 1],
        },
        max_iters=4,
    )


def _build_population(space, size):
    keys = list(space.sizes.keys())
    indices = [range(space.sizes[k]) for k in keys]
    all_inds = []
    for idx in product(*indices):
        all_inds.append(Individual(dict(zip(keys, idx))))
        if len(all_inds) == size:
            break
    return Population(all_inds)


def _build_ga(space, checkpoint_path, n_gen):
    selection = Selection.get("tournament", k=2, ratio=0.5, elitism=0.0, replacement=True)
    crossover = Crossover.get("ux", prob=0.9, mode="random")
    mutation = Mutation(space, prob=0.20)
    mating = Mating(space, selection, crossover, mutation, max_iters=8)
    survival = Survival.get("fitness")

    def evaluate(individuals):
        scores = []
        for ind in individuals:
            score = ind["DepthU"] * 0.01 + ind["PrefetchGlobalRead"] * 0.3 + ind["SourceSwap"] * 0.1
            scores.append(score)
        return np.array([scores], dtype=np.float32)

    ga = GeneticAlgorithm(
        space,
        mating,
        evaluate=evaluate,
        survival=survival,
        pop_size=6,
        n_gen=n_gen,
        soo=False,
        period=0,
        seed=3,
        verbose=0,
        checkpoint_path=checkpoint_path,
    )
    return ga, mating


def test_ga_checkpoint_resume_roundtrip(monkeypatch, tmp_path):
    checkpoint_path = str(tmp_path / "ductile_ga.checkpoint")
    space = _build_space()
    initial_pop = _build_population(space, 6)
    monkeypatch.setattr(space, "sample", lambda *args, **kwargs: initial_pop.copy())

    ga, mating = _build_ga(space, checkpoint_path=checkpoint_path, n_gen=2)
    monkeypatch.setattr(mating, "__call__", lambda pop, n_offsprings=None: pop.copy())

    best_first, _ = ga.optimize()
    assert len(best_first) >= 1
    assert len(ga.stats["f_max"]) == 2

    ga_resume, mating_resume = _build_ga(space, checkpoint_path=checkpoint_path, n_gen=3)
    monkeypatch.setattr(mating_resume, "__call__", lambda pop, n_offsprings=None: pop.copy())

    ga_resume.load(checkpoint_path)
    best_resumed, _ = ga_resume.optimize()

    assert len(best_resumed) >= 1
    assert len(ga_resume.stats["f_max"]) == 3


def test_ga_load_rejects_mismatched_space_map(tmp_path):
    space = _build_space()
    ga, _ = _build_ga(space, checkpoint_path=str(tmp_path / "unused.checkpoint"), n_gen=2)

    bad_checkpoint = {
        "gen": 1,
        "soo": False,
        "space_map": {
            "DepthU": [32, 64],
            "PrefetchGlobalRead": [1, 2],
            "SourceSwap": [0, 1],
        },
        "stats": {},
        "best": None,
        "n_evals": 0,
        "old_pop": [],
        "pop": [],
        "pop_size": 6,
        "_pop_size": 6,
        "decay_type": "none",
        "random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
    }

    with pytest.raises(ValueError, match="space.map mismatch"):
        ga.load(bad_checkpoint)


def test_ga_load_rejects_missing_required_fields(tmp_path):
    space = _build_space()
    ga, _ = _build_ga(space, checkpoint_path=str(tmp_path / "unused.checkpoint"), n_gen=2)

    incomplete_checkpoint = {
        "gen": 1,
        "soo": False,
        "space_map": space.map,
        # Intentionally missing several required keys.
    }

    with pytest.raises(ValueError, match="missing required fields"):
        ga.load(incomplete_checkpoint)


def test_ga_load_rejects_soo_mismatch(tmp_path):
    space = _build_space()
    ga, _ = _build_ga(space, checkpoint_path=str(tmp_path / "unused.checkpoint"), n_gen=2)

    bad_checkpoint = {
        "gen": 1,
        "soo": True,
        "space_map": space.map,
        "stats": {},
        "best": None,
        "n_evals": 0,
        "old_pop": [],
        "pop": [],
        "pop_size": 6,
        "_pop_size": 6,
        "decay_type": "none",
        "random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
    }

    with pytest.raises(ValueError, match="soo mismatch"):
        ga.load(bad_checkpoint)


def test_ga_load_rejects_unknown_decay_type(tmp_path):
    space = _build_space()
    ga, _ = _build_ga(space, checkpoint_path=str(tmp_path / "unused.checkpoint"), n_gen=2)

    bad_checkpoint = {
        "gen": 1,
        "soo": False,
        "space_map": space.map,
        "stats": {},
        "best": None,
        "n_evals": 0,
        "old_pop": [],
        "pop": [],
        "pop_size": 6,
        "_pop_size": 6,
        "decay_type": "mystery",
        "random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
    }

    with pytest.raises(ValueError, match="unknown decay_type"):
        ga.load(bad_checkpoint)


def _build_wide_space():
    return SearchSpace(
        {
            "DepthU": [16, 32, 64, 128, 256, 512],
            "PrefetchGlobalRead": [1, 2, 3],
            "SourceSwap": [0, 1],
            "StaggerU": [0, 4, 8, 16],
        },
        max_iters=50,
    )


def _build_recording_ga(space, checkpoint_path, n_gen, fail_on_call=None, seeds=None):
    """A GA whose evaluate records each population it gets and raises on the given call, like a killed run."""
    selection = Selection.get("tournament", k=2, ratio=0.5, elitism=0.0, replacement=True)
    crossover = Crossover.get("ux", prob=0.9, mode="random")
    mutation = Mutation(space, prob=0.3)
    mating = Mating(space, selection, crossover, mutation, max_iters=50)
    seen = []

    def evaluate(individuals):
        seen.append([dict(ind) for ind in individuals])
        if fail_on_call == len(seen):
            raise RuntimeError("benchmark client stopped")
        return np.array([[ind["DepthU"] * 0.01 + ind["PrefetchGlobalRead"] * 0.3 + ind["StaggerU"] * 0.02
                          for ind in individuals]], dtype=np.float32)

    ga = GeneticAlgorithm(space, mating, evaluate=evaluate, survival=Survival.get("fitness"), pop_size=8,
                          n_gen=n_gen, soo=False, period=0, seed=3, verbose=0, checkpoint_path=checkpoint_path,
                          auto_pop_size=False, seeds=seeds)
    return ga, seen


def _as_set(population):
    return {tuple(sorted(ind.items())) for ind in population}


def test_ga_resume_redraws_a_generation_that_did_not_finish(tmp_path):
    checkpoint_path = str(tmp_path / "ductile_ga.checkpoint")
    ga, seen = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=3, fail_on_call=2)
    with pytest.raises(RuntimeError):
        ga.optimize()
    interrupted = seen[-1]

    ga_resume, seen_resume = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=3)
    ga_resume.load(checkpoint_path)
    assert ga_resume._resume_state["attempts"] == 1
    survivors = _as_set(ga_resume.space.transform(Population(ga_resume._resume_state["old_pop"])))
    ga_resume.optimize()

    assert _as_set(seen_resume[0]) != _as_set(interrupted)
    assert not _as_set(seen_resume[0]) & (_as_set(interrupted) - survivors)
    assert len(ga_resume.stats["f_max"]) == 3


def test_ga_resume_samples_a_generation_that_mating_cannot_draw_again(tmp_path):
    checkpoint_path = str(tmp_path / "ductile_ga.checkpoint")
    ga, _ = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=3, fail_on_call=2)
    with pytest.raises(RuntimeError):
        ga.optimize()

    ga_resume, seen_resume = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=3)
    ga_resume.load(checkpoint_path)
    mate = ga_resume.mating
    calls = []

    def exhausted_once(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise MatingExhaustedError("no new offspring")
        return mate(*args, **kwargs)

    ga_resume.mating = exhausted_once
    ga_resume.optimize()

    assert seen_resume[0]
    assert len(ga_resume.stats["f_max"]) == 3


def test_ga_resume_redraws_a_first_generation_that_did_not_finish(tmp_path):
    checkpoint_path = str(tmp_path / "ductile_ga.checkpoint")
    ga, seen = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=2, fail_on_call=1)
    with pytest.raises(RuntimeError):
        ga.optimize()

    ga_resume, seen_resume = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=2)
    ga_resume.load(checkpoint_path)
    ga_resume.optimize()

    assert _as_set(seen_resume[0]) != _as_set(seen[0])
    assert len(ga_resume.stats["f_max"]) == 2


def test_ga_resume_keeps_the_population_of_a_finished_generation(tmp_path):
    checkpoint_path = str(tmp_path / "ductile_ga.checkpoint")
    ga, _ = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=1)
    ga.optimize()

    ga_resume, seen_resume = _build_recording_ga(_build_wide_space(), checkpoint_path, n_gen=2)
    ga_resume.load(checkpoint_path)
    assert ga_resume._resume_state["attempts"] == 0
    expected = _as_set(ga_resume.space.transform(Population(ga_resume._resume_state["pop"])))
    ga_resume.optimize()

    assert _as_set(seen_resume[0]) == expected


def test_ga_seeds_join_the_first_generation(tmp_path):
    space = _build_wide_space()
    seed = Individual({"DepthU": 0, "PrefetchGlobalRead": 0, "SourceSwap": 1, "StaggerU": 3})
    ga, seen = _build_recording_ga(space, str(tmp_path / "ductile_ga.checkpoint"), n_gen=1, seeds=[seed])
    ga.optimize()

    assert {"DepthU": 16, "PrefetchGlobalRead": 1, "SourceSwap": 1, "StaggerU": 16} in seen[0]
    assert len(seen[0]) == 8


def test_ga_rejects_seeds_that_are_not_individuals(tmp_path):
    with pytest.raises(ValueError, match="seeds must be a list of Individual"):
        _build_recording_ga(_build_wide_space(), str(tmp_path / "unused.checkpoint"), n_gen=1,
                            seeds=[{"DepthU": 0}])


def test_ga_top_returns_the_best_distinct_candidates_first(tmp_path):
    ga, _ = _build_recording_ga(_build_wide_space(), str(tmp_path / "ductile_ga.checkpoint"), n_gen=3)
    ga.optimize()

    top = ga.top(4)
    scores = [ind["DepthU"] * 0.01 + ind["PrefetchGlobalRead"] * 0.3 + ind["StaggerU"] * 0.02 for ind in top]
    assert len(top) == 4
    assert len({tuple(sorted(ind.items())) for ind in top}) == 4
    assert scores == sorted(scores, reverse=True)


def _scored(depth_u, scores):
    ind = Individual({"DepthU": depth_u, "PrefetchGlobalRead": 0, "SourceSwap": 0, "StaggerU": 0})
    ind.G = np.array(scores, dtype=np.float32)
    return ind


@pytest.mark.parametrize("soo, expected", [
    # Several objectives: the best of each size in turn.
    (False, [16, 32, 64, 128]),
    # One objective: mean score relative to the best of each size.
    (True, [64, 16, 32, 128]),
])
def test_ga_top_orders_candidates_of_several_sizes(tmp_path, soo, expected):
    ga, _ = _build_recording_ga(_build_wide_space(), str(tmp_path / "unused.checkpoint"), n_gen=1)
    ga.soo = soo
    ga._candidates = Population([
        _scored(0, [10.0, 1.0]),
        _scored(1, [1.0, 10.0]),
        _scored(2, [9.0, 9.0]),
        _scored(3, [8.0, 2.0]),
        _scored(0, [10.0, 1.0]),
    ])

    assert [ind["DepthU"] for ind in ga.top(4)] == expected
