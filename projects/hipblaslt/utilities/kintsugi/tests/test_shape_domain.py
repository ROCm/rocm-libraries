# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packed zero-shot GEMM domains, including the API and storage boundaries."""

import itertools
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from kintsugi.advisor import models, spec
from kintsugi.advisor.zeroshot import scoring, shapes, synth

from .advisor_cases import needs_generator


def _domain(a="H", b="H", d="H", budget=16 << 30, cus=80):
    return shapes.domain(
        "test", models.Types(a, b, d, "S"), profile={"N_CU": cus, "totalGlobalMem": budget}
    )


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv(shapes.MEMORY_SETTING, raising=False)


@needs_generator
def test_storage_sizes_cover_the_generator_type_catalog():
    from tensilelite.Utilities.DataTypes import TYPE_PROPERTIES

    # Int64's register count is not its storage width (Utilities/DataTypes.py).
    expected = {
        t.char: np.dtype("int64").itemsize if t.hip == "int64_t" else 4 * t.reg
        for t in TYPE_PROPERTIES.values()
    }
    assert spec.TYPE_BYTES == expected


def test_limits_follow_kernel_arguments_and_the_layout_batch_count():
    library = Path(__file__).resolve().parents[3] / "library"
    public = (library / "include/hipblaslt/hipblaslt-ext.hpp").read_text()
    args = public.split("struct UserArguments", 1)[1].split("};", 1)[0]
    widths = {
        name: np.iinfo(dtype).max for dtype, name in re.findall(r"\b(u?int\d+)_t\s+(\w+);", args)
    }
    layout = (library / "src/amd_detail/rocblaslt/src/include/handle.h").read_text()
    dtype = re.search(r"\b(u?int\d+)_t\s+batch_count\b", layout).group(1)
    # Ample capacity makes the argument types the only limits on individual axes.
    domain = _domain(budget=1 << 50)
    for axis in shapes.AXES:
        limit = min(widths[axis], np.iinfo(dtype).max) if axis == "batch" else widths[axis]
        assert domain["box"][axis] == [1, limit]
        shape = dict.fromkeys(shapes.AXES, 1)
        for value in (0, -1, limit + 1):
            reason = shapes.outside_reason(dict(shape, **{axis: value}), domain)
            if (axis, value) == ("k", 0):  # still dispatched, because the epilogue runs
                assert reason is None
            else:
                assert axis in reason
        shape[axis] = limit
        assert shapes.outside_reason(shape, domain) is None
    for operand in "ABCD":
        assert domain["index"]["stride_max"] == widths[f"stride{operand}2"]


@pytest.mark.parametrize("other", ["m", "n", "k"])
def test_only_active_packed_batch_strides_must_fit(other):
    domain = _domain(budget=1 << 44)
    problem = dict(m=1 << 16, n=1 << 16, k=1 << 16, batch=1)
    problem[other] = 1
    assert shapes.outside_reason(problem, domain) is None
    problem["batch"] = 2
    assert "stride" in shapes.outside_reason(problem, domain)


@pytest.mark.parametrize("char", spec.TYPE_BYTES)
def test_projected_limits_are_tight_for_every_element_size(char):
    domain = _domain(char, "F6", "F4", budget=257)
    assert json.loads(json.dumps(domain)) == domain
    for axis, (lo, hi) in domain["box"].items():
        shape = dict.fromkeys(shapes.AXES, 1)
        shape[axis] = hi
        assert lo == 1
        assert shapes.outside_reason(shape, domain) is None
        m, n, k, batch = shapes.key(shape)
        expected = sum(
            math.ceil(count * byte_width * batch)
            for count, byte_width in ((m * k, spec.TYPE_BYTES[char]), (k * n, 0.75), (m * n, 0.5))
        )
        assert shapes.operand_bytes(shape, domain) == expected <= 257
        shape[axis] += 1
        assert shapes.operand_bytes(shape, domain) > 257
    assert "budget" in shapes.outside_reason(dict(m=10, n=10, k=10, batch=3), domain)


def test_device_budget_and_override_record_their_source(monkeypatch):
    assert "totalGlobalMem" in _domain()["memory"]["source"]
    monkeypatch.setenv(shapes.MEMORY_SETTING, "1234")
    domain = _domain()
    assert domain["memory"]["source"] == shapes.MEMORY_SETTING
    assert domain["memory"]["budget_bytes"] == 1234
    assert domain["box"]["batch"] == [1, 1234 // 6]
    with pytest.raises(ValueError, match="exceeds"):
        _domain(budget=1000)
    monkeypatch.setenv(shapes.MEMORY_SETTING, "1")
    with pytest.raises(ValueError, match="cannot hold"):
        _domain()
    for junk in ("", "-5", "1e9", "0"):
        monkeypatch.setenv(shapes.MEMORY_SETTING, junk)
        with pytest.raises(ValueError, match="positive number of bytes|invalid operand budget"):
            _domain()


def test_no_budget_is_assumed_without_a_reported_or_recorded_one(monkeypatch):
    types = models.Types("H", "H", "H", "S")
    with pytest.raises(ValueError, match=f"no operand memory budget.*{shapes.MEMORY_SETTING}"):
        shapes.domain("test", types, profile={"N_CU": 80})
    monkeypatch.setenv(shapes.MEMORY_SETTING, str(1 << 20))
    memory = shapes.domain("test", types, profile={"N_CU": 80})["memory"]
    assert (memory["budget_bytes"], memory["source"]) == (1 << 20, shapes.MEMORY_SETTING)
    with pytest.raises(ValueError, match="compute-unit"):
        _domain(cus=0)


def test_domain_query_uses_the_selected_device_when_available(monkeypatch):
    selected = SimpleNamespace(hardware={"N_CU": 120}, device={"totalGlobalMem": 4096})
    native = SimpleNamespace(hardware_profile=lambda _: {"N_CU": 60})
    monkeypatch.setattr(scoring, "native_module", lambda: (native, ""))
    monkeypatch.setattr(scoring, "profile", lambda module, arch: selected, raising=False)
    types = models.Types("H", "H", "H", "S")
    domain = shapes.domain("test", types)
    assert domain == shapes.domain("test", types, profile=selected)
    assert domain["compute_units"] == 120
    assert domain["memory"]["budget_bytes"] == 4096


def _beyond(shape):
    return {axis for axis in shapes.AXES if shape[axis] > shapes.LARGE_EDGE[axis]}


def test_every_set_of_large_axes_has_a_stratum():
    # Enumerated here, not read from the sampler, so that a missing mix fails.
    mixes = [set(c) for r in range(1, 5) for c in itertools.combinations(shapes.AXES, r)]
    assert len(mixes) == 15 and len(shapes.LARGE) == 15
    domain = _domain(budget=1 << 50)
    excluded = {}
    sample = shapes.boundary_strata(3, 8, domain, excluded=excluded)
    assert not excluded
    by_name = {}
    for shape in sample:
        by_name.setdefault(shape["stratum"], []).append(shape)
    assert set(by_name) == set(shapes.STRATA)
    found = []
    for name, beyond in shapes.LARGE.items():
        assert len(by_name[name]) == 8
        for shape in by_name[name]:
            assert _beyond(shape) == set(beyond)
            assert all(shape[a] <= shapes.REFERENCE_TILE for a in "mnk" if a not in beyond)
            assert shapes.outside_reason(shape, domain) is None
        found.append(set(beyond))
    assert sorted(map(sorted, found)) == sorted(map(sorted, mixes))


def test_infeasible_mixes_are_reported_one_by_one():
    domain = _domain()
    excluded = {}
    sample = shapes.boundary_strata(3, 32, domain, excluded=excluded)
    assert sample == shapes.boundary_strata(3, 32, domain)
    assert sample != shapes.boundary_strata(4, 32, domain)
    assert len({shapes.key(s) for s in sample}) == len(sample)
    drawn = {s["stratum"] for s in sample}
    assert not drawn & set(excluded) and drawn | set(excluded) == set(shapes.STRATA)
    # 16 GiB of FP16 holds every mix but those of two large matrix axes beside a large batch
    # (above 1,024), and every part of every batch stratum.
    mixes = ["large_m_n_batch", "large_m_k_batch", "large_n_k_batch", "large_m_n_k_batch"]
    assert list(excluded) == mixes and all("budget" in excluded[name] for name in mixes)
    assert {s["batch"] for s in sample if s["stratum"] == "batch_saturation"} == {79, 80, 81}
    small = _domain(budget=1 << 20)
    excluded = {}
    feasible = {s["stratum"] for s in shapes.boundary_strata(3, 32, small, excluded=excluded)}
    # A stratum is drawn, or named itself, or both drawn and named part by part: a batch
    # stratum names the size classes 1 MiB cannot hold beside its batch counts.
    whole = {name for name in excluded if " " not in name}
    parts = {name.split(" ")[0] for name in excluded if " " in name}
    assert not feasible & whole and feasible | whole == set(shapes.STRATA)
    assert parts and parts <= feasible & set(shapes.BATCH_STRATA)
    assert "budget" in excluded["large_m_n"]
    assert {"large_m", "large_k", "large_batch"} <= feasible
    # 2 * 65 * 3 * 65 * 65 bytes of odd sizes at a batch of 65 are more than 1 MiB.
    assert "budget" in excluded["batch_65_1024 unaligned"]
    assert "batch_65_1024" in feasible and "budget" in excluded["batch_above_1024"]


def test_caps_bound_the_draws_and_name_what_they_remove():
    domain = _domain()
    caps = dict(max_mnk=1 << 40, max_elements=1 << 30)
    limits = shapes.capped(domain, **caps)
    assert "caps" not in domain and limits["caps"] == caps
    assert limits["box"]["batch"][1] == (1 << 30) // 3 < domain["box"]["batch"][1]
    excluded = {}
    sample = shapes.sobol(64, 5, limits) + shapes.boundary_strata(5, 4, limits, excluded=excluded)
    for shape in sample:
        m, n, k, batch = shapes.key(shape)
        assert batch * m * n * k <= caps["max_mnk"]
        assert batch * (m * k + k * n + m * n) <= caps["max_elements"]
    # 32769 * 32769 elements of D alone exceed 2^30.
    for name in ("large_m_n", "large_m_k", "large_n_k"):
        assert "max_elements" in excluded[name]
    assert {s["stratum"] for s in sample} | set(excluded) == {"sobol", *shapes.STRATA}
    wide = shapes.capped(domain, max_mnk=1 << 62, max_elements=1 << 33)
    assert {"large_m_n", "large_m_k", "large_n_k"} <= {
        s["stratum"] for s in shapes.boundary_strata(5, 4, wide)
    }
    with pytest.raises(ValueError, match="unknown caps"):
        shapes.capped(domain, max_bytes=1)
    with pytest.raises(ValueError, match="1x1x1"):
        shapes.capped(domain, max_elements=2)
    # A stratum whose smallest size fits and whose draws do not is named with what it got.
    # The primes range over what the memory holds, and under this cap only 2 x 2 x 2 fits.
    tight = shapes.capped(domain, max_mnk=8)
    excluded = {}
    drawn = {s["stratum"] for s in shapes.boundary_strata(5, 4, tight, excluded=excluded)}
    assert excluded["prime"] == "prime: only 0 of 4 proposals fit the shape domain"
    # A batch is large above 1,024, and under a product cap of 8 the batch axis ends at 8.
    assert excluded["large_batch"] == "batch outside [1, 8]"
    assert drawn == {shapes.EPILOGUE_ONLY}
    assert drawn | set(excluded) == set(shapes.STRATA)


def test_zero_k_is_a_stratum_of_its_own():
    domain = _domain()
    sample = [s for s in shapes.boundary_strata(3, 32, domain) if s["k"] == 0]
    assert len(sample) == 32 and {s["stratum"] for s in sample} == {shapes.EPILOGUE_ONLY}
    assert all(s["k"] > 0 for s in shapes.sobol(256, 3, domain))
    for shape in sample:
        assert shapes.outside_reason(shape, domain) is None
        m, n, _, batch = shapes.key(shape)
        assert min(m, n, batch) >= 1
        assert shapes.operand_bytes(shape, domain) == 2 * m * n * batch  # A and B are empty
    assert any(s["batch"] > 1 for s in sample)
    assert shapes.to_problems(sample[:1]) == [{a: sample[0][a] for a in shapes.AXES}]
    near = [s["k"] for s in shapes.refinements(dict(m=8, n=8, k=1, batch=1), domain)]
    assert 0 in near and min(near) == 0
    # The host returns before selecting a kernel for an empty output or batch.
    for axis in ("m", "n", "batch"):
        empty = dict(dict(m=4, n=4, k=4, batch=1), **{axis: 0})
        assert axis in shapes.outside_reason(empty, domain)
    older = {k: v for k, v in domain.items() if k != shapes.EPILOGUE_ONLY}
    assert "k" in shapes.outside_reason(sample[0], older)
    excluded = {}
    drawn = {s["stratum"] for s in shapes.boundary_strata(3, 4, older, excluded=excluded)}
    assert shapes.EPILOGUE_ONLY not in drawn and "K = 0" in excluded[shapes.EPILOGUE_ONLY]


@pytest.mark.parametrize("largest", [1, 3, 33])
def test_tiny_strata_at_the_minimum_partner_budget(largest):
    # FP16 with one tiny dimension and both other dimensions at their lower bound.
    budget = 2 * (64 * 64 + 2 * largest * 64)
    domain = _domain(budget=budget)
    excluded = {}
    sample = shapes.boundary_strata(3, 32, domain, excluded=excluded)
    assert all(shapes.outside_reason(s, domain) is None for s in sample)
    for axis in ("m", "n"):
        found = {s[axis] for s in sample if s["stratum"] == f"tiny_{axis}"}
        assert min(found) == 1 and max(found) == largest
        if largest < 33:
            assert "budget" in excluded[f"tiny_{axis} >= {largest + 1}"]


@pytest.mark.parametrize("char", spec.TYPE_BYTES)
def test_draws_and_local_neighbours_respect_joint_limits(char):
    domain = _domain(char, char, char, budget=1 << 30)
    sample = shapes.sobol(256, 9, domain)
    assert any(s["batch"] == 1 for s in sample)
    assert any(s["batch"] > 1 for s in sample)
    assert sample == shapes.sobol(256, 9, json.loads(json.dumps(domain)))
    sample += shapes.boundary_strata(9, 8, domain)
    nearby = [point for s in sample[::10] for point in shapes.refinements(s, domain)]
    # The neighbours of a size move its batch count where the budget holds a second matrix.
    # The first size of a sample is a single GEMM, which may fill the budget alone.
    roomy = next(s for s in sample if 2 * shapes.operand_bytes(s, domain) <= 1 << 30)
    assert any(s["batch"] != roomy["batch"] for s in shapes.refinements(roomy, domain))
    for s in sample + nearby:
        m, n, k, batch = shapes.key(s)
        elements = m * k, k * n, m * n
        assert all(1 <= size <= shapes.INDEX_MAX for size in (m, n))
        assert 0 <= k <= shapes.INDEX_MAX and (k or s["stratum"] != "sobol")
        assert 1 <= batch <= shapes.BATCH_MAX
        assert batch == 1 or max(elements) <= shapes.INDEX_MAX
        assert sum(math.ceil(x * batch * spec.TYPE_BYTES[char]) for x in elements) <= 1 << 30


def test_saturation_uses_the_batch_and_scorer_profile():
    search = object.__new__(synth.Synthesis)
    search.types = models.Types("H", "H", "H", "S")
    search.device = models.hardware(
        "test", override=dict(compute_units=32, clock_ghz=2, hbm_gbps=500, peak_tflops={"f16": 50})
    )
    # Two reference tiles per matrix. A batch of 40 exactly fills 80 CUs.
    points = [dict(m=129, n=128, k=128, batch=b) for b in (1, 39, 40)]
    search.domain = _domain(cus=80)
    sample = search._annotate([dict(s) for s in points])
    assert [s["regime"].split("/")[-1] for s in sample] == ["starved", "starved", "saturated"]
    assert len({s["regime"].split("/")[1] for s in sample}) == 1
    assert sample[2]["bytes"] == 40 * sample[0]["bytes"]
    search.domain = _domain(cus=81)
    assert search._annotate(sample)[2]["regime"].endswith("/9-64/starved")
    # The batch part of a regime is the batch bucket of the size.
    assert [s["regime"].split("/")[2] for s in sample] == ["1", "9-64", "9-64"]
    assert shapes.to_problems(sample) == points
