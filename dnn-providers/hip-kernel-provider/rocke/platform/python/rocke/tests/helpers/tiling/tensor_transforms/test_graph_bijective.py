# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`graph_injective` with forward propagation and the xor rule, and `graph_bijective`
(AICK-3607, F12 steps 1 and 2).

Each analysis answer is checked against enumeration. A random-graph test checks soundness: a `True`
from either analysis is never wrong.
"""

from __future__ import annotations

import itertools
import random

import pytest

from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.tensor_transforms import (
    embed,
    graph_bijective,
    graph_injective,
    inputs,
    make_transform_graph,
    merge,
    outputs,
    unmerge,
    xor,
)


def _images(graph, ranges):
    return [
        graph.evaluate(c)
        for c in itertools.product(*(range(lo, hi) for lo, hi in ranges))
    ]


def _injective(graph, ranges) -> bool:
    images = _images(graph, ranges)
    return len(set(images)) == len(images)


def _bijective(graph, ranges, codomain) -> bool:
    images = set(_images(graph, ranges))
    box = set(itertools.product(*(range(n) for n in codomain)))
    return _injective(graph, ranges) and images == box


# The four kernel swizzles of `test_swizzle.py`, plus the gfx942 K128 swizzle (`limit=8` on 16 chunks).
KERNEL_SWIZZLES = [
    XorSwizzle(64, 1, 0),
    XorSwizzle(128, 0, 0),
    XorSwizzle(64, 2, 1),
    XorSwizzle(256, 0, 0, limit=8),
]


@pytest.mark.parametrize("sw", KERNEL_SWIZZLES, ids=str)
def test_the_kernel_swizzles_are_proven_bijections(sw):
    rows = 64
    graph = sw.graph(rows)
    ranges = ((0, rows), (0, sw.chunks))
    assert graph_injective(graph, ranges)
    assert graph_bijective(graph, ranges)
    assert _bijective(graph, ranges, (rows, sw.chunks))


def test_a_swizzle_that_drops_the_chunk_is_not_injective():
    graph = make_transform_graph(
        inputs(row=8, chunk=8),
        xor(("row", "chunk"), into=("row_x", "chunk_x")),
        outputs("row_x"),
    )
    ranges = ((0, 8), (0, 8))
    assert not graph_injective(graph, ranges)
    assert not _injective(graph, ranges)


def test_a_collision_before_the_xor_is_found():
    """`a + b` collides; the xor after it cannot undo that."""
    graph = make_transform_graph(
        inputs(a=4, b=4, c=8),
        embed(("a", "b"), into="s", coeffs=(1, 1)),
        unmerge("c", into=("c_hi", "c_lo"), lengths=(1, 8)),
        merge(("c_hi", "c_lo"), into="cc", lengths=(1, 8)),
        outputs("s", "cc"),
    )
    ranges = ((0, 4), (0, 4), (0, 8))
    assert not graph_injective(graph, ranges)
    assert not _injective(graph, ranges)


def test_a_strided_embed_is_injective_but_leaves_holes():
    graph = make_transform_graph(
        inputs(i=4), embed(("i",), into="x", coeffs=(2,)), outputs("x")
    )
    ranges = ((0, 4),)
    assert graph_injective(graph, ranges)
    # The embed output has no declared domain: the default box is unknown.
    assert not graph_bijective(graph, ranges)
    assert not graph_bijective(graph, ranges, codomain=(8,))
    assert not graph_bijective(graph, ranges, codomain=(4,))  # x reaches 6
    dense = make_transform_graph(
        inputs(i=4), embed(("i",), into="x", coeffs=(1,)), outputs("x")
    )
    assert graph_bijective(dense, ranges, codomain=(4,))


def test_a_smaller_input_range_is_not_onto_the_domain():
    graph = XorSwizzle(128, 0, 0).graph(64)
    assert graph_injective(graph, ((0, 32), (0, 8)))
    assert not graph_bijective(graph, ((0, 32), (0, 8)))
    assert graph_bijective(graph, ((0, 32), (0, 8)), codomain=(32, 8))


def test_an_unbounded_input_is_not_proven_bijective():
    graph = make_transform_graph(
        inputs(row=None, col=4),
        embed(("row", "col"), into="flat", coeffs=(4, 1)),
        outputs("flat"),
    )
    assert graph_injective(graph, ((0, None), (0, 4)))
    assert not graph_bijective(graph, ((0, None), (0, 4)), codomain=(64,))


def test_graph_bijective_checks_its_codomain():
    graph = XorSwizzle(128, 0, 0).graph(64)
    with pytest.raises(ValueError, match="codomain has 1 lengths"):
        graph_bijective(graph, ((0, 64), (0, 8)), codomain=(512,))
    with pytest.raises(ValueError, match="ints >= 1"):
        graph_bijective(graph, ((0, 64), (0, 8)), codomain=(64, 0))


def _random_graph(rng: random.Random):
    """A small graph of unmerge, merge, embed and xor steps over power-of-two domains."""
    names = iter(f"c{i}" for i in range(100))
    a, b = rng.choice((2, 4, 8)), rng.choice((2, 4, 8))
    domains = {"a": a, "b": b}
    steps = []
    for _ in range(rng.randint(1, 4)):
        kind = rng.choice(("unmerge", "merge", "embed", "xor"))
        sized = [n for n, d in domains.items() if d is not None]
        if kind == "unmerge":
            src = rng.choice(sized)
            if domains[src] < 2:
                continue
            lo = rng.choice([d for d in (2, 4) if domains[src] % d == 0] or [1])
            hi, low = next(names), next(names)
            steps.append(unmerge(src, into=(hi, low), lengths=(domains[src] // lo, lo)))
            domains.update({hi: domains[src] // lo, low: lo})
        elif kind == "merge" and len(sized) >= 2:
            x, y = rng.sample(sized, 2)
            out = next(names)
            steps.append(merge((x, y), into=out, lengths=(domains[x], domains[y])))
            domains[out] = domains[x] * domains[y]
        elif kind == "embed" and len(domains) >= 2:
            x, y = rng.sample(list(domains), 2)
            out = next(names)
            coeffs = (rng.choice((1, 2, 4, 8)), rng.choice((0, 1, 2, 4)))
            steps.append(embed((x, y), into=out, coeffs=coeffs))
            domains[out] = None
        elif kind == "xor" and len(sized) >= 2:
            x, y = rng.sample(sized, 2)
            ox, oy = next(names), next(names)
            steps.append(xor((x, y), into=(ox, oy)))
            domains.update({ox: domains[x], oy: domains[y]})
    outs = rng.sample(list(domains), rng.randint(1, min(3, len(domains))))
    return make_transform_graph(inputs(a=a, b=b), *steps, outputs(*outs)), (
        (0, a),
        (0, b),
    )


def test_a_true_answer_is_never_wrong_on_random_graphs():
    rng = random.Random(3607)
    proven = built = 0
    for _ in range(3000):
        try:
            graph, ranges = _random_graph(rng)
        except ValueError:
            continue  # a step the builder refuses (a coordinate read twice by merge, ...)
        built += 1
        truth = _injective(graph, ranges)
        if graph_injective(graph, ranges):
            proven += 1
            assert truth, graph
        codomain = tuple(graph.edge(n).domain for n in graph.outputs)
        if graph_bijective(graph, ranges):
            assert _bijective(graph, ranges, codomain), graph
    assert built > 1000 and proven > 100
