# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The solution-index API: every solution for a problem, not just the heuristic's, by UID.

Each test names the bug it would catch. Listing returns hundreds or thousands of solutions, so
the tests that run solutions sample a fixed-seed subset rather than running every one.
"""

import random
import types

import numpy as np
import pytest

import hipblaslt
from test_matmul import Problem

c = hipblaslt._core

# --- UID text, no GPU ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "uid,text",
    [
        (0, "0u0"),
        (200, "0u3E"),
        (61, "0uz"),
        (62, "0u10"),
        (2**64 - 1, "0uLygHa16AHYF"),
    ],
)
def test_uid_text_round_trips(uid, text):
    assert hipblaslt.format_uid(uid) == text
    assert hipblaslt.parse_uid(text) == uid


def test_uid_text_is_checked():
    assert hipblaslt.parse_uid("0U3E") == 200  # readers accept 0U
    for bad in ["3E", "0u", "0u03E", "0u3-", "0uLygHa16AHYG"]:
        with pytest.raises(ValueError):
            hipblaslt.parse_uid(bad)
    with pytest.raises(ValueError):
        hipblaslt.format_uid(-1)


def test_a_uid_that_matches_two_solutions_raises_and_names_both(monkeypatch):
    # Fails if the lookup quietly returns the first match. The build rejects duplicate UIDs in
    # the shipped library, so this mocks the listing.
    twin = [
        types.SimpleNamespace(
            algo=types.SimpleNamespace(solution_uid=7, solution_index=i)
        )
        for i in (11, 12)
    ]
    monkeypatch.setattr(hipblaslt._ext, "all_algos_for", lambda *a, **k: twin)
    with pytest.raises(LookupError, match="indices 11, 12"):
        hipblaslt.find_algo_by_uid(None, 7, None, None, None, None, None)


def test_uid_zero_names_no_solution():
    with pytest.raises(ValueError, match="UID 0"):
        hipblaslt.find_algo_by_uid(None, 0, None, None, None, None, None)
    with pytest.raises(ValueError, match="UID 0"):
        hipblaslt.find_algo_by_uid(None, "0u0", None, None, None, None, None)


# --- On a GPU -----------------------------------------------------------------------------------


@pytest.fixture
def handle():
    with c.Handle() as h:
        yield h


def _listed(handle, p):
    return hipblaslt.all_algos_for(handle, p.desc, p.la, p.lb, p.lc, p.ld)


def _supported(handle, p, results, want, seed=0):
    """Up to `want` results that support p, in a fixed-seed order, each checked."""
    order = list(results)
    random.Random(seed).shuffle(order)
    out = []
    for r in order:
        if c.ext.matmul_is_algo_supported(
            handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        ) is not None:  # fmt: skip
            out.append(r)
            if len(out) == want:
                break
    return out


def _run(handle, p, r):
    n = r.algo.checked_workspace
    return p.run(
        handle, r, workspace=c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
    )


# What a caller gets from heuristic() by default.
_OFFERED = 32


@pytest.mark.gpu
def test_listing_finds_more_than_the_heuristic(handle):
    p = Problem(np.float16, 256, 256, 256, seed=1)
    listed = _listed(handle, p)
    offered = p.heuristic(handle, max_results=_OFFERED)
    # Recorded per architecture in the PR description.
    print(f"{len(listed)} listed, {len(offered)} offered")
    assert len(listed) > len(offered) > 0
    assert all(r.algo.heuristic_rank is None for r in listed)


@pytest.mark.gpu
def test_index_round_trip(handle):
    # Fails if solution_index is wired to the heuristic rank instead of the catalog.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    sample = random.Random(2).sample(_listed(handle, p), 16)
    indices = [r.algo.solution_index for r in sample]
    assert all(i >= 0 for i in indices)
    assert [c.ext.get_index_from_algo(r.algo) for r in sample] == indices
    fetched = c.ext.get_algos_from_index(handle, indices)
    assert sorted(r.algo.solution_index for r in fetched) == sorted(indices)
    assert {r.algo.solution_uid for r in fetched} == {
        r.algo.solution_uid for r in sample
    }


@pytest.mark.gpu
def test_a_solution_that_cant_take_the_problem_is_rejected(handle):
    # Fails if the binding ignores matmulIsAlgoSupported's status. Solutions for this problem
    # type include ones a 256-cube doesn't fit, and a rejected one records no workspace.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    rejected = None
    for r in _listed(handle, p):
        if c.ext.matmul_is_algo_supported(handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo) is None:  # fmt: skip
            rejected = r
            break
    assert rejected is not None, "every listed solution took the problem"
    assert rejected.algo.checked_workspace is None
    with pytest.raises(ValueError, match="check it with ext.matmul_is_algo_supported"):
        p.run(handle, rejected, workspace=None)


@pytest.mark.gpu
def test_the_support_check_updates_the_result_in_place(handle):
    # hipBLASLt updates the problem saved inside the algo. Fails if the binding checks a copy.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    assert r.algo.checked_workspace is not None


@pytest.mark.gpu
def test_a_solution_the_heuristic_never_offers_runs_correctly(handle):
    # The headline. Fails if matmul() can't run a solution it didn't get from the heuristic.
    # Some architectures' heuristic, asked for enough results, returns nearly every solution that
    # fits: gfx1151's leaves out 5 of 147 for this fp16 problem. Those are preferred; where there
    # are none, it falls back to solutions outside the default offer.
    p = Problem(np.float16, 2048, 2048, 256, seed=1)
    listed = _listed(handle, p)
    chosen = []
    for max_results in (1024, _OFFERED):
        offered = {
            r.algo.solution_index for r in p.heuristic(handle, max_results=max_results)
        }
        others = [r for r in listed if r.algo.solution_index not in offered]
        chosen = _supported(handle, p, others, 3, seed=3)
        if chosen:
            break
    assert chosen, "no listed solution outside the heuristic's offer took this problem"
    for r in chosen:
        p.check(_run(handle, p, r))


@pytest.mark.gpu
def test_a_listed_solution_needs_its_checked_workspace(handle):
    # Fails if matmul() bypasses the workspace check on this path: an unchecked listed solution
    # is refused, and so is a workspace smaller than the check reported.
    p = Problem(np.float16, 16, 16, 65536, seed=5)
    listed = _listed(handle, p)
    with pytest.raises(ValueError, match="check it with ext.matmul_is_algo_supported"):
        p.run(handle, listed[0], workspace=None)
    needing = [r for r in _supported(handle, p, listed, 64) if r.algo.checked_workspace]
    assert needing, "no listed solution needing a workspace took a long-K fp16 problem"
    r = needing[0]
    small = c.DeviceArray.empty([r.algo.checked_workspace - 1], c.DataType.R_8I)
    with pytest.raises(
        ValueError, match=f"needs a workspace of {r.algo.checked_workspace}"
    ):
        p.run(handle, r, workspace=small)


@pytest.mark.gpu
def test_every_shipped_solution_has_its_own_uid(handle):
    # Fails if solution_uid is wired to the index, or the library was built without UIDs.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    listed = _listed(handle, p)
    uids = [r.algo.solution_uid for r in listed]
    assert 0 not in uids
    assert len(set(uids)) == len(uids)
    sample = random.Random(4).sample(listed, 16)
    assert [c.ext.get_uid_from_algo(handle, r.algo) for r in sample] == [
        r.algo.solution_uid for r in sample
    ]


@pytest.mark.gpu
def test_a_solution_is_found_again_by_its_uid(handle):
    # Fails if the lookup matches on the wrong field.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1, seed=5)
    text = hipblaslt.format_uid(r.algo.solution_uid)
    for key in (r.algo.solution_uid, text):
        found = hipblaslt.find_algo_by_uid(handle, key, p.desc, p.la, p.lb, p.lc, p.ld)
        assert found.algo.solution_index == r.algo.solution_index
        assert found.algo.checked_workspace == r.algo.checked_workspace
    expected = _run(handle, p, r)
    np.testing.assert_array_equal(_run(handle, p, found), expected)


@pytest.mark.gpu
def test_an_unknown_uid_isnt_found(handle):
    p = Problem(np.float16, 256, 256, 256, seed=1)
    uids = {r.algo.solution_uid for r in _listed(handle, p)}
    missing = next(u for u in range(1, 1000) if u not in uids)
    with pytest.raises(LookupError, match="no solution for this problem type"):
        hipblaslt.find_algo_by_uid(handle, missing, p.desc, p.la, p.lb, p.lc, p.ld)
