# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What ``scoring`` says of MX block sizes.

``ranking_blocks`` gives the sizes the runtime hands to the ranking, and ``capability``
reports whether a ranking latency changes with a block. The scorer module here is a stand-in
whose latencies and refusals each test states, so no scorer is built or needed.
"""

from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import scoring

from .advisor_cases import needs_generator

SQUARE, DEEP, TALL, BATCHED = scoring.MX_PROBE_SHAPES
KIND = scoring.problem_type_of("Float4", block_a=32, block_b=32)


class Scorer:
    """A stand-in scorer module with matrix instructions for one type.

    ``answer(blocks, tile, shape)`` gives the microseconds of a ranking, or the words the
    scorer refuses it with. ``blocks`` are the two MX block sizes of the problem type and
    ``tile`` is the kernel's matrix instruction tile.
    """

    def __init__(self, answer, instructions=((16, 16, 32, 1),)):
        self.answer, self.listed = answer, [list(row) for row in instructions]

    def profile(self, arch, device, policy):
        return SimpleNamespace(
            device={"kind": "nominal", "arch": arch},
            hardware={"wavefront_size": 64, "N_CU": 4},
            uniform_summation_order=False,
            num_cus=4,
            stream_k_scheduling_mode=0,
            contention_unknown=False,
        )

    def data_types(self):
        return [{"name": name, "id": code} for code, name in enumerate(("Float", "Float4", "E8"))]

    def instructions(self, arch, device):
        return {"Float4": {"instructions": self.listed}}

    def rank_inputs(self, native, problem_type, kernel, shape):
        problem = dict.fromkeys(("a_dtype", "b_dtype", "mi_dtype"), "Float4")
        problem.update(c_dtype="Float", d_dtype="Float")
        problem["a_mx_block_size"] = problem_type["MXBlockA"]
        problem["b_mx_block_size"] = problem_type["MXBlockB"]
        return {"problem": problem}

    def rank_latency(self, native, problem_type, kernel, shape):
        blocks = (problem_type["MXBlockA"], problem_type["MXBlockB"])
        answer = self.answer(blocks, tuple(kernel["matrixInstruction"][:2]), shape)
        if isinstance(answer, str):
            return {"status": "rejected", "us": None, "detail": answer, "mi_known": True}
        return {"status": "ok", "us": answer, "detail": "", "mi_known": True}


def capability(monkeypatch, scorer):
    """``scoring.capability`` of ``KIND`` as the stand-in ``scorer`` answers it."""
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    monkeypatch.setattr(scoring, "native_module", lambda executable=None: (scorer, ""))
    return scoring.capability("gfxX", KIND)


def test_a_block_is_read_by_the_score_where_two_latencies_differ(monkeypatch):
    def costed(blocks, tile, shape):
        # A's block moves the latency at the tall size alone. B's block moves it nowhere.
        return 12.5 if blocks[0] and shape == TALL else 10.0

    report = capability(monkeypatch, Scorer(costed))
    assert report["status"] == "scoreable" and report["reason"] == ""
    assert report["mx"] == {
        "blocks": {"MXBlockA": 32, "MXBlockB": 32},
        "ranking_inputs": {"a_mx_block_size": 32, "b_mx_block_size": 32},
        "read_by_the_score": {"MXBlockA": True, "MXBlockB": False},
        "not_modelled": {**scoring.MX_NOT_MODELLED, "MXBlockB": scoring.MX_BLOCK_NOT_COSTED},
    }


def test_a_refused_ranking_shows_no_latency_change(monkeypatch):
    """A size the scorer refuses with a block or without it gives no latency to compare, so
    it does not make the block one the score reads."""

    def one_sided(blocks, tile, shape):
        # Refused without A's block at every size but the square one, and with B's block at
        # the deep one. Every latency is the same.
        if (not blocks[0] and shape != SQUARE) or (blocks[1] and shape == DEEP):
            return "the model rejected the launch"
        return 10.0

    report = capability(monkeypatch, Scorer(one_sided))
    assert report["status"] == "scoreable"
    assert report["mx"]["read_by_the_score"] == {"MXBlockA": False, "MXBlockB": False}
    assert report["mx"]["not_modelled"] == {
        **scoring.MX_NOT_MODELLED,
        **dict.fromkeys(scoring.MX_BLOCKS, scoring.MX_BLOCK_NOT_COSTED),
    }

    def refused_alike(blocks, tile, shape):
        return "the model rejected the launch" if shape == BATCHED else 10.0

    report = capability(monkeypatch, Scorer(refused_alike))
    assert report["mx"]["read_by_the_score"] == {"MXBlockA": False, "MXBlockB": False}


def test_capability_ranks_each_instruction_until_the_scorer_takes_one(monkeypatch):
    """The probe is a one-wave kernel of the largest tile the scorer ranks."""

    def small_only(blocks, tile, shape):
        return "LDS capacity exceeded" if tile == (32, 32) else 10.0

    listed = ((16, 16, 32, 1), (32, 32, 16, 1))
    report = capability(monkeypatch, Scorer(small_only, listed))
    assert report["instructions"] == [[32, 32, 16, 1], [16, 16, 32, 1]]
    assert report["status"] == "scoreable"
    assert report["probe"]["matrix_instruction"] == [16, 16, 32, 1]
    # When the scorer ranks no instruction, its first refusal is the reason.
    report = capability(monkeypatch, Scorer(lambda *asked: f"refused {asked[1]}", listed))
    assert report["status"] == "unscoreable" and report["reason"] == "refused (32, 32)"
    assert report["mx"]["read_by_the_score"] == {"MXBlockA": False, "MXBlockB": False}


def test_the_ranking_is_given_each_block_times_its_free_extent():
    """``ranking_blocks`` reads the integer fields of a problem type and changes none."""
    kind = {"MXBlockA": 32, "MXBlockFreeA": 4, "MXBlockB": 32, "MXBlockFreeB": 1}
    stated = dict(kind)
    assert scoring.ranking_blocks(kind) == {"MXBlockA": 128, "MXBlockB": 32}
    assert kind == stated
    made = scoring.problem_type_of("Float4", block_a=16, block_b=32, block_free_b=8)
    assert scoring.ranking_blocks(made) == {"MXBlockA": 16, "MXBlockB": 256}
    # A free extent that is missing, None or 0 counts as 1, as in the runtime.
    for free in ({}, {"MXBlockFreeA": None}, {"MXBlockFreeA": 0}):
        assert scoring.ranking_blocks({"MXBlockA": 32, **free}) == {"MXBlockA": 32, "MXBlockB": 0}
    # An operand without a block gets 0, whatever its free extent is.
    unscaled = {"MXBlockA": 0, "MXBlockFreeA": 4, "MXBlockB": None, "MXBlockFreeB": 8}
    assert scoring.ranking_blocks(unscaled) == {"MXBlockA": 0, "MXBlockB": 0}
    assert scoring.ranking_blocks({}) == {"MXBlockA": 0, "MXBlockB": 0}
    # The list form of a config is not read here. TensileLite splits it into the two fields.
    for tile in ([4, 32], (4, 32), [32]):
        with pytest.raises(TypeError):
            scoring.ranking_blocks({"MXBlockA": tile})
        with pytest.raises(TypeError):
            scoring.ranking_blocks({"MXBlockA": 32, "MXBlockFreeA": tile})


@needs_generator
def test_the_list_form_of_a_block_is_ranked_as_tensilelite_splits_it():
    """What ``capability`` does with a ``[free, k]`` block before the scorer sees it."""
    from tensilelite.SolutionStructs.Problem import normalizeMXBlockTile

    kind = {"MXBlockA": [4, 32], "MXBlockB": [32]}
    for side in "AB":
        normalizeMXBlockTile(kind, side)
    assert kind == {"MXBlockA": 32, "MXBlockFreeA": 4, "MXBlockB": 32, "MXBlockFreeB": 1}
    assert scoring.ranking_blocks(kind) == {"MXBlockA": 128, "MXBlockB": 32}
