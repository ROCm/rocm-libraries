# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`chain_graphs`: run one coordinate graph, then feed its outputs to the inputs of another."""

from __future__ import annotations

import pytest

from rocke.tiling.tensor_transforms import (
    chain_graphs,
    embed,
    graph_injective,
    inputs,
    make_transform_graph,
    outputs,
    unmerge,
    xor,
)


def split(rows=64):
    return make_transform_graph(
        inputs(r=rows), unmerge("r", ("hi", "lo"), (rows // 8, 8)), outputs("hi", "lo")
    )


def join(hi=8, lo=8):
    return make_transform_graph(
        inputs(a=hi, b=lo), embed(("a", "b"), "x", (lo, 1)), outputs("x")
    )


def test_a_split_then_a_join_is_the_identity():
    chained = chain_graphs(split(), join())

    assert tuple(chained.inputs) == ("r",)
    assert chained.outputs == ("x",)
    assert [chained.evaluate((r,))[0] for r in range(64)] == list(range(64))
    assert graph_injective(chained, ((0, 64),))


def test_the_chain_equals_the_two_steps_run_in_turn():
    first = make_transform_graph(
        inputs(row=16, chunk=4),
        xor(("chunk", "row"), ("chunk_k", "row_x")),
        outputs("row_x", "chunk_k"),
    )
    second = make_transform_graph(
        inputs(p=16, q=4), embed(("p", "q"), "addr", (4, 1)), outputs("addr")
    )
    chained = chain_graphs(first, second)

    for row in range(16):
        for chunk in range(4):
            mid = first.evaluate((row, chunk))
            assert chained.evaluate((row, chunk)) == second.evaluate(mid)


def test_the_output_count_must_match_the_input_count():
    with pytest.raises(ValueError, match="2 outputs .* 1 inputs"):
        chain_graphs(
            split(),
            make_transform_graph(inputs(a=8), embed(("a",), "x", (1,)), outputs("x")),
        )


def test_a_name_written_by_both_graphs_is_refused():
    second = make_transform_graph(
        inputs(a=8, b=8), embed(("a", "b"), "hi", (8, 1)), outputs("hi")
    )

    with pytest.raises(ValueError, match="writes 'hi'"):
        chain_graphs(split(), second)


def test_two_declared_domains_must_be_equal():
    with pytest.raises(ValueError, match="domain 8, but input 'a'.*declares 4"):
        chain_graphs(split(), join(hi=4, lo=8))


def test_an_output_without_a_domain_is_checked_through_its_range():
    first = make_transform_graph(
        inputs(a=4, b=4), embed(("a", "b"), "x", (4, 1)), outputs("x")
    )  # [0, 16)
    fits = make_transform_graph(
        inputs(y=16), unmerge("y", ("p", "q"), (4, 4)), outputs("p", "q")
    )
    small = make_transform_graph(
        inputs(y=8), unmerge("y", ("p", "q"), (2, 4)), outputs("p", "q")
    )

    assert chain_graphs(first, fits).evaluate((3, 2)) == (3, 2)
    with pytest.raises(
        ValueError, match=r"ranges over \[0, 16\), outside the domain \[0, 8\)"
    ):
        chain_graphs(first, small)


def test_an_unbounded_input_cannot_prove_a_declared_domain():
    first = make_transform_graph(inputs(a=None), embed(("a",), "x", (1,)), outputs("x"))
    second = make_transform_graph(
        inputs(y=16), unmerge("y", ("p", "q"), (4, 4)), outputs("p", "q")
    )

    with pytest.raises(ValueError, match="runtime length"):
        chain_graphs(first, second)
