# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Library and job records written with the earlier names of the selection statistics and of the
search (regret, held-out, adversarial, holes, frontier, genes, genome, seeding, targets) read
under the current ones. The earlier forms are written out here as the code that made them
wrote them.
"""

import copy

from kintsugi.advisor.zeroshot import challenge, driver, names, provenance, shapes, synth

from . import zeroshot_fakes as fakes
from .test_certificate_stats import _synthesize

SIZE = {"m": 77, "n": 79, "k": 83, "batch": 1}
STATS = {"sizes": 9, "mean": 0.01, "p95": 0.02, "worst": 0.04, "tail_mean_5pct": 0.04}
EARLIER_LIMITS = {"worst": 0.05, "p95": 0.03, "flat": 0.001, "hole_rounds": 4}
LIMITS = {"worst_loss": 0.05, "p95_loss": 0.03, "min_gain": 0.001, "extra_rounds": 4}
EARLIER_CHECK = {
    "passes": False,
    "stop": "resource cutoff: hole rounds exhausted (certificate fails)",  # text is kept
    "regret_of": "the kernel the runtime dispatches",
    "heldout_worst_best_member": 0.03,
    "train_worst": 0.04,
    "train_p95": 0.02,
    "worst_target": 0.05,
    "p95_target": 0.03,
    "heldout_worst": 0.07,
    "heldout_p95": 0.02,
    "adversarial_worst": 0.2,
    "residual_holes": 3,
    "holes": {"dense": 2, "local": 1},
    "missing_scores": 0,
    "missing_scores_by_split": {"train": 0, "heldout": 0, "adversarial": 0, "meaning": "m"},
    "final_test": {"sizes": 4, "worst": 0.06, "p95": 0.02, "unserved": 0, "passes": False},
    "uncovered": {"train": 0, "heldout": 1, "adversarial": 2, "meaning": "m"},
    "regret_reference": "the frontier's best kernel at each size",
}
CHECK = {
    "passes": False,
    "stop": "resource cutoff: hole rounds exhausted (certificate fails)",
    "loss_of": "the kernel the runtime dispatches",
    "unseen_worst_loss_best_member": 0.03,
    "train_worst_loss": 0.04,
    "train_p95_loss": 0.02,
    "worst_loss_limit": 0.05,
    "p95_loss_limit": 0.03,
    "unseen_worst_loss": 0.07,
    "unseen_p95_loss": 0.02,
    "worst_case_loss": 0.2,
    "sizes_above_limit": 3,
    "sizes_above_limit_by_sample": {"dense": 2, "local": 1},
    "missing_scores": 0,
    "missing_scores_by_split": {"train": 0, "unseen": 0, "worst_case": 0, "meaning": "m"},
    "final_test": {
        "sizes": 4,
        "worst_loss": 0.06,
        "p95_loss": 0.02,
        "unserved": 0,
        "passes": False,
    },
    "uncovered": {"train": 0, "unseen": 1, "worst_case": 2, "meaning": "m"},
    "loss_reference": "the frontier's best kernel at each size",  # text is kept
}
EARLIER_RECORD = {
    "schema": "kintsugi.zero-shot/1",
    "type": "f16->f16/f32",
    "layout": "NN",
    "targets": dict(EARLIER_LIMITS),
    "search": {"seed": 7, "generations": 40, "offspring": 48},
    "seeding": {"mode": "mi", "matrix_instruction": [16, 16, 16, 1], "refused": []},
    "sizes": {
        "axes": ["m", "n", "k", "batch"],
        "splits": {
            "train": [[11, 13, 17, 1]],
            "heldout": [[11, 13, 17, 2]],
            "validation": [[11, 13, 17, 3]],
            "final_test": [[11, 13, 17, 4]],
        },
        "train": 1,
        "heldout": 1,
        "validation": 1,
        "final_test": 1,
        "probes": [[11, 13, 17, 12]],
        "feedback": 1,
    },
    "genes": {
        "schema": "kintsugi.zero-shot-genes/1",
        "mode": "mi",
        "genes": {"dual": {"searched": True, "seeded_at": True}, "sk": {"searched": False}},
        "usage": {"selected": {"dual": {"requested": ["True"], "derived": ["True"]}}},
    },
    "seed_legal": 3,
    "seed_refused": 1,
    "feature_seeds": {"tried": 2, "legal": 1},
    "narrow_seeds": {"tried": 1, "legal": 1},
    "rounds": [
        {
            "round": 0,
            "kernels": 2,
            "frontier": 5,
            "train_regret": dict(STATS),
            "train_regimes_failing": [],
            "heldout_regret": dict(STATS),
            "heldout_regimes": {"square": dict(STATS)},
            "heldout_regret_best_member": dict(STATS),
            "heldout_unserved_by_set": 0,
            "adversarial_unserved_by_set": 1,
            "adversarial_unique_holes": 3,
            "heldout_regimes_failing": ["square"],
            "heldout_uncovered": 1,
            "heldout_uncovered_examples": [dict(SIZE, regime="square")],
            "train_uncovered": 0,
            "adversarial_uncovered": 2,
            "adversarial_searched": 2,
            "adversarial_sizes": [[77, 79, 83, 1], [101, 103, 107, 1]],
            "feedback_sizes": [dict(SIZE, regime="square", stratum="adversarial", regret=0.2)],
            "adversarial_worst_regret": 0.2,
            "holes_above_target": 3,
            "holes": {"dense": 2, "local": 1},
            "missing_scores": 0,
            "missing_scores_by_split": {"train": 0, "heldout": 0, "adversarial": 0},
            "worst_holes": [dict(SIZE, regret=0.2, regime="square", stratum="adversarial-refine")],
            "uncovered_holes": [dict(SIZE, regime="square", stratum="adversarial")],
            "unscored_holes": [dict(SIZE, regime="square", stratum="adversarial")],
            "certificate_reasons": ["heldout: worst 0.0700 > 0.05"],  # text is kept
            "stop": "stalled: hole-targeted search found no new kernel",  # text is kept
            "new_kernels_from_hole_search": 0,
            "focused_elites": 0,
        }
    ],
    "train_regret": {
        "all": dict(STATS),
        "unservable_examples": [dict(SIZE, regime="square", stratum="adversarial")],
    },
    "refine_trace": [
        {
            "stop": "banded",
            "fallback_validation": {"mean": 0.9, "worst_regret": 0.3},
            "chosen": {"bands": 2, "validation_mean": 0.95, "validation_worst_regret": 0.1},
            "per_band_count": [{"bands": 1, "validation_worst_regret": 0.3}],
        }
    ],
    "kernels": [{"genome": {"wt0": 2}, "solution_uid": "u"}],
    "withdrawn_by_loader": [{"genome": {"wt0": 1}}],
    "certificate": dict(EARLIER_CHECK),
}
RECORD = {
    "schema": "kintsugi.zero-shot/1",
    "type": "f16->f16/f32",
    "layout": "NN",
    "limits": dict(LIMITS),
    "search": {"seed": 7, "generations": 40, "offspring": 48},
    "kernel_family": {"family": "mi", "matrix_instruction": [16, 16, 16, 1], "refused": []},
    "sizes": {
        "axes": ["m", "n", "k", "batch"],
        "splits": {
            "train": [[11, 13, 17, 1]],
            "unseen": [[11, 13, 17, 2]],
            "routing": [[11, 13, 17, 3]],
            "final_test": [[11, 13, 17, 4]],
        },
        "train": 1,
        "unseen": 1,
        "routing": 1,
        "final_test": 1,
        "probes": [[11, 13, 17, 12]],
        "feedback": 1,
    },
    "search_space": {
        "schema": "kintsugi.zero-shot-search-space/1",
        "family": "mi",
        "parameters": {
            "dual": {"searched": True, "starting_values": True},
            "sk": {"searched": False},
        },
        "usage": {"selected": {"dual": {"requested": ["True"], "derived": ["True"]}}},
    },
    "starting_kernels_legal": 3,
    "starting_kernels_refused": 1,
    "feature_starting_kernels": {"tried": 2, "legal": 1},
    "narrow_read_starting_kernels": {"tried": 1, "legal": 1},
    "rounds": [
        {
            "round": 0,
            "kernels": 2,
            "shortlist": 5,
            "train_loss": dict(STATS),
            "train_regimes_failing": [],
            "unseen_loss": dict(STATS),
            "unseen_regimes": {"square": dict(STATS)},
            "unseen_loss_best_member": dict(STATS),
            "unseen_unserved_by_set": 0,
            "worst_case_unserved_by_set": 1,
            "worst_case_distinct_sizes_above_limit": 3,
            "unseen_regimes_failing": ["square"],
            "unseen_uncovered": 1,
            "unseen_uncovered_examples": [dict(SIZE, regime="square")],
            "train_uncovered": 0,
            "worst_case_uncovered": 2,
            "worst_case_searched": 2,
            "worst_case_sizes": [[77, 79, 83, 1], [101, 103, 107, 1]],
            "feedback_sizes": [dict(SIZE, regime="square", stratum="worst_case", loss=0.2)],
            "worst_case_loss": 0.2,
            "sizes_above_limit": 3,
            "sizes_above_limit_by_sample": {"dense": 2, "local": 1},
            "missing_scores": 0,
            "missing_scores_by_split": {"train": 0, "unseen": 0, "worst_case": 0},
            "worst_sizes": [dict(SIZE, loss=0.2, regime="square", stratum="worst_case_local")],
            "uncovered_sizes": [dict(SIZE, regime="square", stratum="worst_case")],
            "unscored_sizes": [dict(SIZE, regime="square", stratum="worst_case")],
            "selection_check_reasons": ["heldout: worst 0.0700 > 0.05"],
            "stop": "stalled: hole-targeted search found no new kernel",
            "new_kernels_from_targeted_search": 0,
            "focused_elites": 0,
        }
    ],
    "train_loss": {
        "all": dict(STATS),
        "unservable_examples": [dict(SIZE, regime="square", stratum="worst_case")],
    },
    "refine_trace": [
        {
            "stop": "banded",
            "fallback_at_routing_sizes": {"mean": 0.9, "worst_loss": 0.3},
            "chosen": {"bands": 2, "routing_mean": 0.95, "routing_worst_loss": 0.1},
            "per_band_count": [{"bands": 1, "routing_worst_loss": 0.3}],
        }
    ],
    "kernels": [{"searched_parameters": {"wt0": 2}, "solution_uid": "u"}],
    "withdrawn_by_loader": [{"searched_parameters": {"wt0": 1}}],
    "selection_check": dict(CHECK),
}
EARLIER_ROW = {
    "type": "f16->f16/f32",
    "layout": "NN",
    "mode": "mi",
    "genes": {"searched": ["dual"], "selected": None},
    "heldout_worst_regret": 0.07,
    "heldout_p95_regret": 0.02,
    "adversarial_worst_regret": 0.2,
    "residual_holes": 3,
    "search": {"seed": 7, "generations": 40, "offspring": 48, "targets": dict(EARLIER_LIMITS)},
}
ROW = {
    "type": "f16->f16/f32",
    "layout": "NN",
    "kernel_family": "mi",
    "search_space": {"searched": ["dual"], "selected": None},
    "unseen_worst_loss": 0.07,
    "unseen_p95_loss": 0.02,
    "worst_case_loss": 0.2,
    "sizes_above_limit": 3,
    "search": {"seed": 7, "generations": 40, "offspring": 48, "limits": dict(LIMITS)},
}
EARLIER_FAMILY = {"mode": "mi", "matrix_instruction": [16, 16, 4, 1]}
FAMILY = {"family": "mi", "matrix_instruction": [16, 16, 4, 1]}


def _type(family_key, family):
    """A problem type's row of the job, with its own details and each layout's verdict."""
    verdict = {"status": "served", family_key: dict(family)}
    return {
        "type": "a",
        "status": "served",
        family_key: dict(family),
        "layouts": {"NN": dict(verdict), "NT": {"status": "excluded", "reason": "r"}},
    }


EARLIER_JOB = {
    "schema": "kintsugi.zero-shot-job/3",
    "libraries": [dict(EARLIER_ROW)],
    "mx_libraries": [dict(EARLIER_ROW, layout="NT")],
    "options": {"seed": 7, "targets": {"hole_rounds": 0}},  # a schema 1 job could set them
    "provenance": {
        "certificate_targets": dict(EARLIER_LIMITS, overridable=False),
        "search": {"seed": 7, "generations": 40, "offspring": 48},
    },
    "effective_request": {"certificate_targets": dict(EARLIER_LIMITS), "seed": 7},
    "served_types": [_type("seeding", EARLIER_FAMILY)],
    "not_served": [_type("seeding", EARLIER_FAMILY)],
}
JOB = {
    "schema": "kintsugi.zero-shot-job/3",
    "libraries": [dict(ROW)],
    "mx_libraries": [dict(ROW, layout="NT")],
    "options": {"seed": 7, "limits": {"extra_rounds": 0}},
    "provenance": {
        "limits": dict(LIMITS, overridable=False),
        "search": {"seed": 7, "generations": 40, "offspring": 48},
    },
    "effective_request": {"limits": dict(LIMITS), "seed": 7},
    "served_types": [_type("kernel_family", FAMILY)],
    "not_served": [_type("kernel_family", FAMILY)],
}
# Every word the earlier names were built from. None may be left in a key.
EARLIER_WORDS = ("regret", "heldout", "adversarial", "hole", "frontier", "genome", "genes")
EARLIER_WORDS += ("seeding", "seeded", "seed_", "_seeds", "targets", "_target", "flat")
EARLIER_WORDS += ("validation_", "fallback_validation")


def _keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys(item)


def _earlier(keys):
    return sorted({key for key in keys if any(word in key for word in EARLIER_WORDS)})


def test_a_library_record_with_the_earlier_names_reads_as_todays():
    before = copy.deepcopy(EARLIER_RECORD)
    found = names.current("library", EARLIER_RECORD)
    assert found == RECORD
    assert EARLIER_RECORD == before and names.current("library", found) == found
    assert names.current("library", RECORD) == RECORD
    # ``targeted`` is the current word for the search a round aims at its failing sizes.
    assert _earlier(_keys(found)) == ["new_kernels_from_targeted_search"]
    assert len(_earlier(_keys(EARLIER_RECORD))) > 40


def test_the_statistics_are_renamed_under_either_name_of_the_check():
    """The section that holds a library's check is renamed by its own rule, whichever is
    applied first. The statistics inside it read the same under either name."""
    earlier = {key: value for key, value in EARLIER_RECORD.items() if key != "certificate"}
    earlier["selection_check"] = dict(EARLIER_CHECK)
    found = names.translate(earlier, names.SEARCH["library"])
    assert found["selection_check"] == CHECK and "certificate" not in found


def test_a_job_record_with_the_earlier_names_reads_as_todays():
    found = names.current("job", EARLIER_JOB)
    assert found == JOB and names.current("job", found) == found
    assert names.current("job", JOB) == JOB
    assert _earlier(_keys(found)) == []
    frozen = {"provenance": dict(EARLIER_JOB["provenance"]), "records": {}}
    assert names.current("freeze", frozen) == {"provenance": JOB["provenance"], "records": {}}


def test_todays_records_hold_no_earlier_name(monkeypatch, tmp_path):
    """What a build writes, a library record as ``synth`` writes it, and the rows and the
    build record of a job."""
    (tmp_path / "library").mkdir()
    record, _ = _synthesize(monkeypatch, tmp_path / "library", final_loss=0.0)
    assert names.current("library", record) == record
    assert set(_earlier(_keys(record))) <= {"new_kernels_from_targeted_search"}
    assert set(record["limits"]) == set(LIMITS) == set(synth.DEFAULT_LIMITS)
    assert set(CHECK) - {"final_test"} <= set(record["selection_check"])
    fakes.install(monkeypatch)
    result = driver.build_all("gfx1201", tmp_path / "job", progress=lambda _m: None)
    assert names.current("job", result) == result
    rows = result["libraries"] + result["mx_libraries"]
    assert rows and _earlier(key for row in rows for key in _keys(row)) == []
    assert _earlier(_keys(result["provenance"])) == []
    assert result["provenance"]["limits"] == dict(synth.DEFAULT_LIMITS, overridable=False)


def test_the_readers_of_a_library_record_take_an_earlier_one_through_its_names():
    record = names.current("library", EARLIER_RECORD)
    row = driver._summary(record)
    assert {key: row[key] for key in ROW if key != "search_space"} == {
        key: value for key, value in ROW.items() if key != "search_space"
    }
    assert row["search_space"]["searched"] == ["dual"] and row["ranked_by_origami"] is True
    assert row["search_space"]["selected"] == RECORD["search_space"]["usage"]["selected"]


def test_the_sizes_a_search_scored_are_read_from_an_earlier_record():
    """The evaluation sizes leave out every size a library's search gave its scorer, which
    are the samples, the probes, each round's worst-case search and what it fed back."""
    today = fakes.shape_record("gfx1201")
    earlier = copy.deepcopy(today)
    sizes = earlier["sizes"]
    sizes["heldout"], sizes["splits"]["heldout"] = sizes.pop("unseen"), sizes["splits"].pop(
        "unseen"
    )
    for step in earlier["rounds"]:
        step["adversarial_sizes"] = step.pop("worst_case_sizes")
        step["adversarial_searched"] = step.pop("worst_case_searched")
        for old, new in (("worst_holes", "worst_sizes"), ("uncovered_holes", "uncovered_sizes")):
            if new in step:
                step[old] = [
                    {("regret" if key == "loss" else key): value for key, value in size.items()}
                    for size in step.pop(new)
                ]
    assert _earlier(_keys(earlier)) and not _earlier(_keys(today))
    found = names.current("library", earlier)
    assert found == today
    probe, fed = (11, 13, 17, 12), (101, 103, 107, 1)
    assert [shapes.key(size) for size in challenge.synthesis_sizes(found)] == [
        *((11, 13, 17, batch) for batch in (1, 2, 3, 4)),  # train, unseen, routing, final test
        probe,
        (11, 13, 17, 5),  # the first round's worst-case search, and what it fed back
        (11, 13, 17, 5),
        (77, 79, 83, 1),  # the last round's, two sizes searched and one fed back
        fed,
        fed,
    ]


def _earlier_limits(limits):
    earlier = {"worst_loss": "worst", "p95_loss": "p95", "min_gain": "flat"}
    earlier["extra_rounds"] = "hole_rounds"
    return {earlier.get(key, key): value for key, value in limits.items()}


def _earlier_job(result):
    """A job record under the earlier names, in its rows and its build record."""
    earlier = copy.deepcopy(result)
    for row in earlier["libraries"] + earlier["mx_libraries"]:
        for old, new in (
            ("mode", "kernel_family"),
            ("genes", "search_space"),
            ("heldout_worst_regret", "unseen_worst_loss"),
            ("heldout_p95_regret", "unseen_p95_loss"),
            ("adversarial_worst_regret", "worst_case_loss"),
            ("residual_holes", "sizes_above_limit"),
        ):
            row[old] = row.pop(new)
        row["search"]["targets"] = _earlier_limits(row["search"].pop("limits"))
    build = earlier["provenance"]
    build["certificate_targets"] = _earlier_limits(build.pop("limits"))
    return earlier


def test_the_verdict_of_a_job_with_the_earlier_names_checks_its_search_settings(
    monkeypatch, tmp_path
):
    """The verdict compares each row's search settings with the build record's. Both carry
    the limits, and a job written with the earlier names gets the same verdict."""
    fakes.install(monkeypatch)
    result = driver.build_all("gfx1201", tmp_path / "job", progress=lambda _m: None)
    earlier = _earlier_job(result)
    assert _earlier(_keys(earlier["libraries"])) and _earlier(_keys(earlier["provenance"]))
    assert names.current("job", earlier) == result
    verdict = driver.verdict(result)
    assert not [why for why in verdict["reasons"] if why.startswith(("search", "provenance"))]
    assert driver.verdict(names.current("job", earlier)) == verdict
    # A worker that ran with another limit than the build record states is still found out.
    earlier["libraries"][0]["search"]["targets"]["worst"] = 0.5
    changed = driver.verdict(names.current("job", earlier))["reasons"]
    assert [why for why in changed if why not in verdict["reasons"]] and all(
        why.startswith("search") for why in changed if why not in verdict["reasons"]
    )
    # And a build record whose limits are not the fixed ones.
    earlier = _earlier_job(result)
    earlier["provenance"]["certificate_targets"]["hole_rounds"] = 9
    changed = driver.verdict(names.current("job", earlier))["reasons"]
    assert "provenance: limits not recorded as the fixed ones" in changed
    recorded = dict(fakes.complete_provenance(), limits=JOB["provenance"]["limits"])
    assert provenance.missing(recorded) == []
