# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""One table of hipDNN bands and the RDNA WMMA mask arguments they bind to.

``BAND_TABLE`` holds hipDNN ``SdpaAttributes`` mask attributes and the
``(bottom_right, window_left, window_right)`` triple the gfx1151 WMMA kernels
must receive for them. The rows are the cases the C++ ingestor's ``maskFor``
is tested on (``TestGfx1151WmmaAttentionMatchers.cpp``:
``BindsCudnnLeftBoundAsFlashAttentionWindowLeft`` and
``DeprecatedCausalFlagsComposeWithBounds``), plus the no-mask and two-sided
bottom-right bands. Both Python translations of a hipDNN graph into an
``AttentionRequest`` are checked against it, each through
``gfx1151.mask_arguments``: ``dispatch.sdpa``'s (``from_hipdnn_graph`` ->
``to_attention_request``) and the spec route's (``spec_from_hipdnn_graph`` ->
``tailor_fwd``). ``dispatch.sdpa`` registers no RDNA candidate, so on these
arches only ``dispatch_attention`` callers (the spec route among them) launch
the kernels; the table pins what either translation would bind. CPU only.
"""

from __future__ import annotations

import pytest

from dispatch.attention.gfx1151 import mask_arguments
from dispatch.attention_spec.from_hipdnn import spec_from_hipdnn_graph
from dispatch.attention_spec.tailor_fwd import tailor_fwd
from dispatch.sdpa import from_hipdnn_graph
from dispatch.sdpa.bind_shared import kept_keys, to_attention_request
from tests.sdpa.test_sdpa_from_hipdnn import B, D, H, S, _graph, _tensor

# (id, SdpaAttributes mask fields, (bottom_right, window_left, window_right))
BAND_TABLE = (
    ("window_7_3", {"left_bound": 7, "right_bound": 3}, (0, 6, 3)),
    ("diagonal_only", {"left_bound": 1, "right_bound": 0}, (0, 0, 0)),
    (
        "causal_left_7",
        {"causal_mask": True, "left_bound": 7, "right_bound": -1},
        (0, 6, 0),
    ),
    (
        "causal_bottom_right_left_7",
        {"causal_mask_bottom_right": True, "left_bound": 7, "right_bound": -1},
        (1, 6, 0),
    ),
    ("causal", {"causal_mask": True}, (0, -1, 0)),
    ("causal_bottom_right", {"causal_mask_bottom_right": True}, (1, -1, 0)),
    (
        "causal_bottom_right_right_3",
        {"causal_mask_bottom_right": True, "right_bound": 3},
        (1, -1, 3),
    ),
    (
        "causal_stored_bottom_right",
        {"causal_mask": True, "diagonal_alignment": "BOTTOM_RIGHT"},
        (1, -1, 0),
    ),
    ("no_mask", {}, (0, -1, -1)),
    (
        "window_7_3_bottom_right",
        {"left_bound": 7, "right_bound": 3, "diagonal_alignment": "BOTTOM_RIGHT"},
        (1, 6, 3),
    ),
    (
        "right_bound_int32_max",
        {"right_bound": 2**31 - 1},
        (0, -1, -1),
    ),
    (
        "window_7_right_int32_max",
        {"left_bound": 7, "right_bound": 2**31 - 1},
        (0, 6, -1),
    ),
)

_IDS = [row[0] for row in BAND_TABLE]


def _wide_graph(attributes):
    """K / V twice as long as Q: no alignment fold applies."""
    graph = _graph(attributes=attributes)
    graph["tensors"][1] = _tensor(1, (B, H, 2 * S, D))
    graph["tensors"][2] = _tensor(2, (B, H, 2 * S, D))
    return graph


def _sdpa_route(graph):
    return mask_arguments(to_attention_request(from_hipdnn_graph(graph, "gfx1151")))


def _spec_route(graph):
    spec, unsupported = spec_from_hipdnn_graph(graph, "gfx1151")
    assert not unsupported
    return mask_arguments(tailor_fwd(spec))


_ROUTES = pytest.mark.parametrize(
    "route", [_sdpa_route, _spec_route], ids=["dispatch_sdpa", "spec"]
)


@_ROUTES
@pytest.mark.parametrize("name, attributes, expected", BAND_TABLE, ids=_IDS)
def test_route_binds_the_table_triple(route, name, attributes, expected):
    got = route(_wide_graph(attributes))
    assert tuple(int(x) for x in got) == expected, name


@_ROUTES
@pytest.mark.parametrize("name, attributes, expected", BAND_TABLE, ids=_IDS)
def test_square_route_keeps_the_table_keys(route, name, attributes, expected):
    """On a square problem hipDNN classifies bottom-right causal as top-left
    (the same keys), so the triple may differ in form: compare kept keys."""
    bottom_right, left, right = route(_graph(attributes=attributes))
    want = kept_keys(S, S, not expected[0], expected[1], expected[2])
    got = kept_keys(S, S, not bottom_right, left, right)
    for a, b in zip(got, want):
        assert a.tolist() == b.tolist(), name
