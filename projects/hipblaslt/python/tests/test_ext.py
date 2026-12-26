# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The solution-index API: every solution for a problem, not just the heuristic's, by UID.

Each test names the bug it would catch. Listing returns hundreds or thousands of solutions, so
the tests that run solutions sample a fixed-seed subset rather than running every one.
"""

import fractions
import numbers
import random
import types

import numpy as np
import pytest

import hipblaslt
from test_matmul import Problem, _stream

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
    for bad in (123, b"0u3E"):
        with pytest.raises(TypeError, match="parse_uid: expected str"):
            hipblaslt.parse_uid(bad)
    with pytest.raises(ValueError):
        hipblaslt.format_uid(-1)
    for bad in (True, False, 3.0, "0u3E"):
        with pytest.raises(TypeError, match="format_uid: a UID is an int"):
            hipblaslt.format_uid(bad)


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


def test_find_algo_by_uid_checks_its_uid_before_listing():
    with pytest.raises(TypeError, match="not bool"):
        hipblaslt.find_algo_by_uid(None, True, None, None, None, None, None)
    with pytest.raises(TypeError, match="not float"):
        hipblaslt.find_algo_by_uid(None, 3.0, None, None, None, None, None)
    with pytest.raises(ValueError, match="isn't a 64-bit unsigned UID"):
        hipblaslt.find_algo_by_uid(None, 2**64, None, None, None, None, None)


def test_find_algo_by_uid_lists_only_single_gemm_solutions(monkeypatch):
    # The support check it ends with, and matmul(), take single GEMMs, so it never lists grouped
    # solutions.
    seen = []
    monkeypatch.setattr(
        hipblaslt._ext, "all_algos_for", lambda *a, **k: seen.append((a, k)) or []
    )
    with pytest.raises(LookupError, match="no solution"):
        hipblaslt.find_algo_by_uid(None, 7, None, None, None, None, None)
    assert seen == [((None,) * 6, {})]
    with pytest.raises(TypeError, match="gemm_type"):
        hipblaslt.find_algo_by_uid(
            None, 7, None, None, None, None, None, gemm_type=c.GemmType.GROUPED_GEMM
        )


def test_a_missing_function_in_an_older_library_is_explained():
    info = hipblaslt._loader.LoadInfo("/r/lib/libhipblaslt.so.1", "rocm-sdk", True)
    for text in (
        "/x/_core.so: undefined symbol: _ZN13hipblaslt_ext14getUidFromAlgoEPvRK22_hipblasLtMatmulAlgo_t",
        "DLL load failed while importing _core: The specified procedure could not be found.",
    ):
        err = hipblaslt._loader.explain_core_import_error(ImportError(text), info)
        assert isinstance(err, hipblaslt.HipblasLtLoadError)
        assert "older than the hipBLASLt these bindings were built against" in str(err)
        assert "/r/lib/libhipblaslt.so.1" in str(err)
    assert (
        hipblaslt._loader.explain_core_import_error(
            ImportError("No module named x"), info
        )
        is None
    )
    assert (
        hipblaslt._loader.explain_core_import_error(
            ImportError("/x/_core.so: undefined symbol:"), info
        )
        is None
    )


def test_a_missing_hip_function_isnt_blamed_on_hipblaslt():
    # Only a missing hipBLASLt symbol means an older libhipblaslt; any other keeps its own error.
    info = hipblaslt._loader.LoadInfo("/r/lib/libhipblaslt.so.1", "rocm-sdk", True)
    err = ImportError("/x/_core.so: undefined symbol: hipStreamSynchronize")
    assert hipblaslt._loader.explain_core_import_error(err, info) is None
    # Windows doesn't name the function, so the message names both likely libraries.
    err = hipblaslt._loader.explain_core_import_error(
        ImportError(
            "DLL load failed while importing _core: The specified procedure could not be found."
        ),
        info,
    )
    assert "or else the HIP runtime" in str(err)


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
    with pytest.raises(ValueError, match="doesn't support this problem"):
        p.run(handle, rejected, workspace=None)


@pytest.mark.gpu
def test_the_support_check_updates_the_result_in_place(handle):
    # Fails if HeuristicResult.algo hands back a copy, so the recorded answer lands elsewhere.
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


_WORKSPACE_PROBLEMS = (
    (np.float16, "N", "N"),
    (np.float16, "T", "N"),
    (np.float32, "N", "N"),
)


def _needs_more_than_listed(handle):
    """A problem and a listed solution whose workspace for it exceeds its listing's."""
    candidates = (
        (np.float16, 256, 256, 256, "N", "N"),
        (np.float16, 256, 256, 8192, "N", "N"),
        (np.float16, 256, 256, 256, "T", "N"),
        (np.float32, 256, 256, 256, "N", "N"),
    )
    for dtype, m, n, k, op_a, op_b in candidates:
        p = Problem(dtype, m, n, k, op_a=op_a, op_b=op_b, seed=1)
        for r in _supported(handle, p, _listed(handle, p), 400, seed=6):
            if r.algo.checked_workspace > r.workspace_size:
                return p, r
    pytest.fail("no listed solution needs more workspace than its listing says")


@pytest.mark.gpu
def test_matmul_holds_a_solution_to_the_workspace_this_problem_needs(handle):
    # Fails if matmul() trusts the listing's workspace_size, which isn't for this problem: run
    # with that much, and the solution would write past the buffer.
    p, r = _needs_more_than_listed(handle)
    short = (
        c.DeviceArray.empty([r.workspace_size], c.DataType.R_8I)
        if r.workspace_size
        else None
    )
    with pytest.raises(
        ValueError, match=rf"needs a workspace of {r.algo.checked_workspace} bytes"
    ):
        p.run(handle, r, workspace=short)


@pytest.mark.gpu
def test_a_check_made_for_another_problem_doesnt_carry_over(handle):
    # matmul() checks against its own problem, so an answer recorded for a smaller problem can't
    # let a bigger one run with too little workspace.
    for dtype, op_a, op_b in _WORKSPACE_PROBLEMS:
        small = Problem(dtype, 256, 256, 256, op_a=op_a, op_b=op_b, seed=1)
        big = Problem(dtype, 2048, 2048, 256, op_a=op_a, op_b=op_b, seed=1)
        for r in _supported(handle, big, _listed(handle, big), 400, seed=7):
            big_need = r.algo.checked_workspace
            small_need = c.ext.matmul_is_algo_supported(
                handle,
                small.desc,
                1.0,
                small.la,
                small.lb,
                0.0,
                small.lc,
                small.ld,
                r.algo,
            )
            if small_need is not None and small_need < big_need:
                ws = (
                    c.DeviceArray.empty([small_need], c.DataType.R_8I)
                    if small_need
                    else None
                )
                with pytest.raises(
                    ValueError, match=rf"needs a workspace of {big_need} bytes"
                ):
                    big.run(handle, r, workspace=ws)
                return
    pytest.fail("no solution needs more workspace for the bigger problem")


@pytest.mark.gpu
def test_a_rejection_clears_an_earlier_check(handle):
    # Fails if checked_workspace keeps an answer from a problem the solution did fit.
    fits = Problem(np.float16, 256, 256, 256, seed=1)
    tiny = Problem(np.float16, 2, 2, 2, seed=1)
    for r in _supported(handle, fits, _listed(handle, fits), 400, seed=8):
        if c.ext.matmul_is_algo_supported(handle, tiny.desc, 1.0, tiny.la, tiny.lb, 0.0, tiny.lc, tiny.ld, r.algo) is None:  # fmt: skip
            assert r.algo.checked_workspace is None
            with pytest.raises(ValueError, match="doesn't support this problem"):
                tiny.run(handle, r, workspace=None)
            return
    pytest.fail("every solution that fits a 256-cube also fits a 2-cube")


@pytest.mark.gpu
def test_heuristic_results_carry_their_catalog_index_and_uid(handle):
    # Fails if a heuristic result's solution_index is its rank, or its UID isn't read.
    p = Problem(np.float16, 256, 256, 256, seed=1)
    offered = p.heuristic(handle, max_results=8)
    assert [c.ext.get_index_from_algo(r.algo) for r in offered] == [
        r.algo.solution_index for r in offered
    ]
    assert [c.ext.get_uid_from_algo(handle, r.algo) for r in offered] == [
        r.algo.solution_uid for r in offered
    ]
    listed = {r.algo.solution_index for r in _listed(handle, p)}
    assert {r.algo.solution_index for r in offered} <= listed


@pytest.mark.gpu
def test_a_solution_fetched_by_index_is_checked_before_it_runs(handle):
    p = Problem(np.float16, 256, 256, 256, seed=1)
    tiny = Problem(np.float16, 2, 2, 2, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1, seed=9)
    (fetched,) = c.ext.get_algos_from_index(handle, [r.algo.solution_index])
    p.check(_run(handle, p, fetched))
    for f in c.ext.get_algos_from_index(
        handle, [x.algo.solution_index for x in _listed(handle, tiny)][:200]
    ):
        if c.ext.matmul_is_algo_supported(handle, tiny.desc, 1.0, tiny.la, tiny.lb, 0.0, tiny.lc, tiny.ld, f.algo) is None:  # fmt: skip
            with pytest.raises(ValueError, match="doesn't support this problem"):
                tiny.run(handle, f, workspace=None)
            return
    pytest.fail("every fetched solution fits a 2-cube")


@pytest.mark.gpu
def test_the_support_check_refuses_a_misread_scale_type(handle):
    # hipBLASLt would read alpha and beta at COMPUTE_32F's width from a double.
    p = Problem(np.float16, 64, 64, 64, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, c.DataType.R_64F)
    with pytest.raises(
        ValueError, match="reads alpha and beta at the compute type's width"
    ):
        c.ext.matmul_is_algo_supported(
            handle, desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )


@pytest.mark.gpu
def test_find_algo_by_uid_refuses_a_solution_that_doesnt_fit(handle):
    tiny = Problem(np.float16, 2, 2, 2, seed=1)
    for r in _listed(handle, tiny):
        if c.ext.matmul_is_algo_supported(handle, tiny.desc, 1.0, tiny.la, tiny.lb, 0.0, tiny.lc, tiny.ld, r.algo) is None:  # fmt: skip
            with pytest.raises(LookupError, match="doesn't support this problem"):
                hipblaslt.find_algo_by_uid(
                    handle,
                    r.algo.solution_uid,
                    tiny.desc,
                    tiny.la,
                    tiny.lb,
                    tiny.lc,
                    tiny.ld,
                )
            return
    pytest.fail("every listed solution fits a 2-cube")


@pytest.mark.gpu
def test_an_algos_repr_names_its_uid(handle):
    p = Problem(np.float16, 256, 256, 256, seed=1)
    r = _listed(handle, p)[0]
    assert f"solution_uid={hipblaslt.format_uid(r.algo.solution_uid)}" in repr(r.algo)
    assert f"solution_index={r.algo.solution_index}" in repr(r.algo)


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


@pytest.mark.gpu
def test_a_tf32_recommendation_runs_even_where_the_check_refuses_it(handle):
    # Where there's no TF32 kernel, the heuristic falls back to FP32 solutions, which
    # matmulIsAlgoSupported then refuses for a TF32 descriptor. matmul() keeps the heuristic's
    # answer for a solution it recommended.
    p = Problem(
        np.float32, 64, 48, 32, seed=12, compute=c.ComputeType.COMPUTE_32F_FAST_TF32
    )
    results = p.heuristic(handle)
    assert results, "no TF32 recommendation"
    out = p.run(handle, results[0])
    # TF32 rounds each input to 10 mantissa bits, which can put each product off by 2^-9 of
    # itself; the sum then accumulates in float32.
    ref = p.reference()
    err = np.abs(out.astype(np.float64) - ref)
    mag = np.abs(p.a.astype(np.float64)) @ np.abs(p.b.astype(np.float64))
    eps32 = float(np.finfo(np.float32).eps)
    bound = (2.0**-9 + p.k * 2.0**-24) * mag + eps32 * np.abs(ref)
    assert float(np.max(err - bound)) <= 0, float(np.max(err))


@pytest.mark.gpu
def test_a_listed_solution_for_row_order_operands_is_refused_clearly(handle):
    # hipBLASLt's check refuses ROW-order operands, which hipblasLtMatmul rewrites, so a listed
    # solution can't be checked for this problem.
    p = Problem(np.float32, 16, 16, 16, seed=13)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    p.la.set_attribute(c.MatrixLayoutAttr.ORDER, c.Order.ROW)
    with pytest.raises(ValueError, match="can't check a listed solution"):
        p.run(handle, r, workspace=None)
    # Called directly, the check raises rather than return None, which means "doesn't fit".
    with pytest.raises(hipblaslt.HipblasLtError, match="NOT_SUPPORTED"):
        c.ext.matmul_is_algo_supported(
            handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )


@pytest.mark.gpu
def test_a_recommendation_is_checked_against_the_problem_it_runs(handle):
    # The heuristic's workspace_size is for the problem it was asked about. Run on a bigger
    # problem, a recommendation needs that problem's workspace; on one it doesn't fit, it's
    # refused rather than run on the heuristic's say-so. Split-K solutions for a small problem
    # need more workspace for a longer k.
    grew = shrank = False
    for dtype, op_a, op_b in _WORKSPACE_PROBLEMS:
        big = Problem(dtype, 256, 256, 8192, op_a=op_a, op_b=op_b, seed=1)
        tiny = Problem(dtype, 2, 2, 2, op_a=op_a, op_b=op_b, seed=1)
        offered = [
            r
            for shape in (
                (64, 64, 1024),
                (128, 128, 4096),
                (32, 32, 2048),
                (64, 128, 8192),
            )
            for r in Problem(dtype, *shape, op_a=op_a, op_b=op_b, seed=1).heuristic(
                handle, 256
            )
        ]
        for r in offered:
            if not shrank:
                tiny_need = c.ext.matmul_is_algo_supported(
                    handle,
                    tiny.desc,
                    1.0,
                    tiny.la,
                    tiny.lb,
                    0.0,
                    tiny.lc,
                    tiny.ld,
                    r.algo,
                )
                if tiny_need is None:
                    with pytest.raises(
                        ValueError, match="doesn't support this problem"
                    ):
                        tiny.run(handle, r, workspace=None)
                    shrank = True
            if not grew:
                big_need = c.ext.matmul_is_algo_supported(
                    handle,
                    big.desc,
                    1.0,
                    big.la,
                    big.lb,
                    0.0,
                    big.lc,
                    big.ld,
                    r.algo,
                )
                if big_need is not None and big_need > r.workspace_size:
                    n = r.workspace_size
                    ws = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
                    with pytest.raises(
                        ValueError, match=rf"needs a workspace of {big_need} bytes"
                    ):
                        big.run(handle, r, workspace=ws)
                    grew = True
            if grew and shrank:
                break
        if grew and shrank:
            break
    assert grew, "no recommendation needs more workspace for the bigger problem"
    assert shrank, "every recommendation fits a 2-cube"


@pytest.mark.gpu
def test_a_solution_without_a_catalog_index_says_so(handle):
    # Some builds hand back an Algo for a negative index (rocRoller's, for example); others refuse
    # the index. Either way the binding doesn't return a meaningless number.
    try:
        fetched = c.ext.get_algos_from_index(handle, [-1])
    except hipblaslt.HipblasLtError:
        return
    for r in fetched:
        assert r.algo.solution_index < 0
        with pytest.raises(ValueError, match="no catalog index"):
            c.ext.get_index_from_algo(r.algo)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "change",
    [
        "pointer-mode",
        "b-shape",
        "pointer-array",
        "bad-ld",
        "overlapping-d",
        "aux-stride",
        "mutating-alpha",
    ],
)
def test_the_support_check_refuses_what_matmul_would(handle, change):
    # hipBLASLt's check approved these (returning 0 bytes); matmul() then refused what it approved.
    p = Problem(np.float16, 64, 64, 64, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    alpha = 1.0
    if change == "pointer-mode":
        p.desc.set_attribute(
            c.MatmulDescAttr.POINTER_MODE, c.PointerMode.ALPHA_DEVICE_VECTOR_BETA_HOST
        )
        match = "matmul_is_algo_supported:.*POINTER_MODE must be HOST"
    elif change == "b-shape":
        p.lb = c.MatrixLayout(p.t, 64, 1, 64)
        match = r"matmul_is_algo_supported: op\(B\) is 64x1"
    elif change == "pointer-array":
        p.la.set_attribute(c.MatrixLayoutAttr.BATCH_MODE, c.BatchMode.POINTER_ARRAY)
        match = "matmul_is_algo_supported:.*STRIDED batches"
    elif change == "bad-ld":
        p.la = c.MatrixLayout(p.t, 64, 64, 1)
        match = "matmul_is_algo_supported:.*smaller than the 64 elements"
    elif change == "overlapping-d":
        for lay in (p.la, p.lb, p.lc, p.ld):
            lay.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, 2)
            lay.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, 64 * 64)
        p.ld.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, 1)
        match = "matmul_is_algo_supported:.*overlapping batches"
    elif change == "aux-stride":
        aux = c.DeviceArray.empty([64, 64], p.t)
        p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE, c.Epilogue.RELU_AUX)
        p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_POINTER, aux.ptr)
        p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_LD, 1 << 31)
        p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_BATCH_STRIDE, 0)
        match = "matmul_is_algo_supported:.*doesn't fit in the 32 bits"
    else:
        # Conversion of alpha can run Python code that mutates the descriptor.
        class MutatingReal:
            def __float__(self):
                p.desc.set_attribute(
                    c.MatmulDescAttr.POINTER_MODE,
                    c.PointerMode.ALPHA_DEVICE_VECTOR_BETA_HOST,
                )
                return 1.0

        numbers.Real.register(MutatingReal)
        alpha = MutatingReal()
        match = "matmul_is_algo_supported:.*POINTER_MODE must be HOST"
    with pytest.raises(ValueError, match=match):
        c.ext.matmul_is_algo_supported(
            handle, p.desc, alpha, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )
    assert r.algo.checked_workspace is None


@pytest.mark.gpu
def test_the_support_check_names_itself_on_non_integer_int32_scale(handle):
    p = Problem(np.float16, 64, 64, 64, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32I, c.DataType.R_32I)
    with pytest.raises(
        ValueError,
        match="matmul_is_algo_supported: alpha must be an int32 for an int32 scale type",
    ):
        c.ext.matmul_is_algo_supported(
            handle,
            desc,
            fractions.Fraction(2**60 + 1, 2**60),
            p.la,
            p.lb,
            0,
            p.lc,
            p.ld,
            r.algo,
        )
    assert r.algo.checked_workspace is None


@pytest.mark.gpu
def test_a_failed_check_clears_the_recorded_workspace(handle):
    # A ROW-order A makes hipBLASLt's check raise NOT_SUPPORTED; the answer recorded for the
    # column-major problem mustn't survive it.
    p = Problem(np.float16, 64, 64, 64, seed=1)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    assert r.algo.checked_workspace is not None
    p.la.set_attribute(c.MatrixLayoutAttr.ORDER, c.Order.ROW)
    with pytest.raises(hipblaslt.HipblasLtError, match="NOT_SUPPORTED"):
        c.ext.matmul_is_algo_supported(
            handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )
    assert r.algo.checked_workspace is None


@pytest.mark.gpu
def test_an_emulated_fixedpoint_recommendation_is_refused_at_another_size(handle):
    # matmulIsAlgoSupported checks the native kernel, not fixed-point emulation's size-dependent
    # workspace, so a heuristic result for one size mustn't run at another.
    small = Problem(
        np.float32,
        16,
        16,
        16,
        seed=1,
        compute=c.ComputeType.COMPUTE_32F_EMULATED_FIXEDPOINT,
    )
    big = Problem(
        np.float32,
        32,
        16,
        16,
        seed=1,
        compute=c.ComputeType.COMPUTE_32F_EMULATED_FIXEDPOINT,
    )
    results = small.heuristic(handle)
    assert results, "no COMPUTE_32F_EMULATED_FIXEDPOINT recommendation"
    with pytest.raises(ValueError, match="A's rows has changed since"):
        big.run(handle, results[0])


@pytest.mark.gpu
def test_the_support_check_waits_for_a_matmul_using_the_descriptor(handle):
    # A matmul holds its descriptor and layouts until its stream is done, so the check can't read
    # them while another thread's GEMM uses them.
    import ctypes
    import threading
    import time

    p = Problem(np.float16, 64, 64, 64, seed=3)
    (r,) = _supported(handle, p, _listed(handle, p), 1)
    n = r.algo.checked_workspace
    ws = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
    other = c.Handle()
    hip, stream = _stream()
    gate = threading.Event()
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: gate.wait(30))
    answers, errors = {}, []

    def run(fn):
        try:
            answers[fn.__name__] = fn()
        except Exception as e:  # reported below
            errors.append(e)

    def gemm():
        c.matmul(other, p.desc, 1.0, p.da, p.la, p.db, p.lb, 0.0, p.dc, p.lc,
                 p.dd, p.ld, r, ws, stream.value)  # fmt: skip

    def check():
        return c.ext.matmul_is_algo_supported(
            handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )

    worker = threading.Thread(target=run, args=(gemm,))
    checker = threading.Thread(target=run, args=(check,))
    try:
        assert hip.hipLaunchHostFunc(stream, callback, None) == 0
        worker.start()
        deadline = time.monotonic() + 30
        while not other.in_use:
            assert time.monotonic() < deadline and worker.is_alive(), errors
            time.sleep(0.01)
        checker.start()
        checker.join(0.5)
        assert checker.is_alive(), "the check didn't wait for the matmul"
        gate.set()
        worker.join(30)
        checker.join(30)
    finally:
        gate.set()
        hip.hipStreamSynchronize(stream)
        hip.hipStreamDestroy(stream)
        other.close()
    assert not errors, errors
    assert answers["check"] == n
