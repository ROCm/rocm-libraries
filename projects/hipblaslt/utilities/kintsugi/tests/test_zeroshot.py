# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Zero-shot (library-free) Origami libraries. The guard, the sampling, the selection and the
runtime's ranking order are tested on the CPU. With TensileLite and a current origami-score,
one small synthesis runs end to end, and so does the library-free MCP server."""

import json
import math
import os

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import guard, scoring, select, shapes
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import InvalidArguments

from . import pick_cases
from .advisor_cases import needs_generator


def scorer_ready():
    """Whether a scorer module with ``rank_latency`` can be loaded."""
    try:
        module, _ = scoring.native_module()
    except (ValueError, ImportError, OSError):
        return False
    return hasattr(module, "rank_latency")


def _reports_mi_known():
    if not scorer_ready():
        return False
    module, _ = scoring.native_module()
    result = module.rank_latency(
        "gfx1201",
        {"DataType": "h", "DestDataType": "h", "ComputeDataType": "s"},
        {"MatrixInstruction": []},
        {"m": 1, "n": 1, "k": 1, "batch": 1},
    )
    return "mi_known" in result


needs_scorer = pytest.mark.skipif(
    not _reports_mi_known(), reason="requires an origami-score built with rank_latency's mi_known"
)


# --- guard -----------------------------------------------------------------------------------


def test_guard_refuses_library_paths_and_records_every_access(tmp_path):
    logic = tmp_path / "x" / "Tensile" / "Logic" / "asm_full"
    logic.mkdir(parents=True)
    (logic / "a.yaml").write_text("x: 1\n")
    denied = tmp_path / "earlier"
    denied.mkdir()
    (denied / "lib.yaml").write_text("x: 1\n")
    mine = tmp_path / "out"
    mine.mkdir()
    (mine / "gfx1201_mine.yaml").write_text("x: 1\n")
    plain = tmp_path / "plain.txt"
    plain.write_text("ok")
    audit = tmp_path / "audit.json"
    with guard.LibraryFree(denied_roots=[denied], allowed_roots=[mine], log_path=audit) as active:
        assert plain.read_text() == "ok"
        assert (mine / "gfx1201_mine.yaml").read_text()  # the job's own directory
        for path in (logic / "a.yaml", denied / "lib.yaml", tmp_path / "TensileLibrary.dat"):
            with pytest.raises(PermissionError):
                open(path, "rb")
        with pytest.raises(PermissionError):
            os.listdir(logic)
    report = json.loads(audit.read_text())
    assert report["clean"] is False
    assert len(active.violations) == 4
    assert {v["event"] for v in report["violations"]} == {"open", "os.listdir"}
    assert str(plain) in report["paths"]
    # Outside the guard the hook stays installed but records and refuses nothing.
    assert (logic / "a.yaml").read_text() == "x: 1\n"
    with guard.LibraryFree() as clean:
        plain.read_text()
    assert clean.report()["clean"] is True


def test_guard_allows_one_active_guard_per_process():
    with guard.LibraryFree():
        with pytest.raises(RuntimeError):
            guard.LibraryFree().__enter__()


def test_audit_trace_separates_reads_from_metadata():
    trace = [
        '12 openat(AT_FDCWD, "/src/Tensile/Logic/asm_full/a.yaml", O_RDONLY) = 3\n',
        '12 newfstatat(AT_FDCWD, "/data/earlier", {st_mode=S_IFDIR}, 0) = 0\n',
        '12 openat(AT_FDCWD, "/usr/lib/libc.so.6", O_RDONLY|O_CLOEXEC) = 3\n',
        '13 execve("/opt/x/TensileLibrary_gfx1201.co", ["x"], 0x0) = -1 ENOENT\n',
    ]
    result = guard.audit_trace(trace, guard.LibraryFree(denied_roots=["/data/earlier"]))
    assert result["lines"] == 4
    assert [v["call"] for v in result["violations"]] == ["openat", "execve"]
    assert [v["call"] for v in result["metadata"]] == ["newfstatat"]


# --- sizes -----------------------------------------------------------------------------------


@pytest.fixture
def shape_domain():
    device = {"N_CU": 80, "totalGlobalMem": 16 << 30}
    return shapes.domain("test", models.Types("H", "H", "H", "S"), profile=device)


def test_sobol_sizes_stay_in_the_box_and_cover_it_in_log_space(shape_domain):
    # Check the proposal distribution in boxes where the joint limits remove no points. One is
    # small on all four axes, the other has the wide single-GEMM ranges (10 GiB of FP16 at their
    # corner).
    wide = {"m": [1, 32768], "n": [1, 32768], "k": [1, 65536], "batch": [1, 1]}
    for box in ({axis: [1, 256] for axis in shapes.AXES}, wide):
        shape_domain["box"] = box
        assert (
            shapes.outside_reason({axis: box[axis][1] for axis in shapes.AXES}, shape_domain)
            is None
        )
        sample = shapes.sobol(512, 7, shape_domain)
        for axis in shapes.AXES:
            values = np.array([s[axis] for s in sample])
            low, high = box[axis]
            assert values.min() >= low and values.max() <= high
            if low == high:
                continue
            if axis == "batch":
                # The batch marginal: a single GEMM has its share of the sizes, and the
                # batched ones are log-uniform from 2 up.
                assert abs(float(np.mean(values == 1)) - shapes.BATCH_SINGLE_SHARE) < 0.02
                values, low = values[values > 1], 2
            # log-uniform, so about half the sizes lie below the box's geometric middle
            middle = np.sqrt(low * high)
            assert 0.35 < float(np.mean(values < middle)) < 0.65
        assert shapes.sobol(64, 7, shape_domain) == shapes.sobol(64, 7, shape_domain)
        assert len(shapes.dedupe(sample + sample)) == len(shapes.dedupe(sample))


def test_boundary_strata_include_skinny_and_tiny_sizes(shape_domain):
    strata = shapes.boundary_strata(3, 8, shape_domain)
    names = {s["stratum"] for s in strata}
    assert len(names) >= 4
    assert any(min(s["m"], s["n"]) <= 16 for s in strata)


# --- selection -------------------------------------------------------------------------------


def test_saturate_reaches_the_floor_and_minimum_cover_is_exact():
    # Three sizes; kernel 3 alone covers everything at 0.95, kernels 0-2 cover one size each.
    E = np.array(
        [
            [1.0, 0.1, 0.1],
            [0.1, 1.0, 0.1],
            [0.1, 0.1, 1.0],
            [0.96, 0.96, 0.96],
        ]
    )
    weights = np.full(3, 1 / 3)
    chosen, _ = select.saturate(E, weights, 0.95)
    assert select.coverage(E, chosen).min() >= 0.95
    cover = select.minimum_cover(E, 0.95)
    assert cover["integer_kernels"] == 1 and cover["integer_status"] == "optimal"
    stats = select.stats(select.coverage(E, [3]), ["a", "a", "b"])
    assert stats["all"]["worst"] == pytest.approx(0.04)
    assert select.meets(stats, 0.05, 0.05) == []
    assert select.meets(stats, 0.01, 0.05) == ["a", "b"]


def test_certificate_bounds_the_facility_location_optimum():
    rng = np.random.default_rng(1)
    E = rng.random((12, 40))
    weights = np.full(40, 1 / 40)
    chosen, _ = select.refine(
        E, weights, ["r"] * 40, [], worst_loss_limit=0.0, p95_loss_limit=0.0, min_gain=0.0
    )
    certificate = select.certificate(E, weights, chosen[:4])
    assert certificate["value"] <= certificate["upper_bound_same_size"] + 1e-12
    assert 0.0 < certificate["certified_ratio"] <= 1.0 + 1e-12


def test_bands_merge_neighbours_with_one_kernel():
    from kintsugi.advisor.zeroshot.synth import _merge

    assert _merge([[0, 2, 5], [2, 4, 5], [4, 9, 1]]) == [[0, 4, 5], [4, 9, 1]]


@needs_generator  # genes come from the generator's catalog
def test_seeds_and_moves_reach_narrow_reads_and_large_vector_tiles():
    import random

    from kintsugi.advisor.zeroshot.synth import mac_params, mi_params, mutate, seed_genomes

    mi = seed_genomes("mi")
    # A leading free size of 1 needs a global read width of 1.
    assert any(genome.get("grvw") == 1 for genome in mi)
    assert mi_params(dict(mi[0], grvw=1), [16, 16, 16, 1])["GlobalReadVectorWidthA"] == 1
    assert "GlobalReadVectorWidthA" not in mi_params(dict(mi[0], grvw=0), [16, 16, 16, 1])
    rng = random.Random(1)
    legacy = {k: v for k, v in mi[0].items() if k != "grvw"}  # a genome without the grvw gene
    children = [mutate(legacy, "mi", rng) for _ in range(200)]  # no KeyError on the missing gene
    assert {child.get("grvw", 0) for child in children} >= {0, 1}
    mac = seed_genomes("mac")
    groups = {tuple(mac_params(g)["WorkGroup"][:2]) for g in mac}
    assert (16, 16) in groups
    assert max(g["tt0"] * g["tt1"] for g in mac) >= 128
    gated = mac_params(dict(mac[0], tt0=8, tt1=8, wg0=16, wg1=16, gate=2))
    assert gated["AssertSizeGreaterThan"] == {0: 255, 1: 255}  # two 128-wide tiles per side
    assert "AssertSizeGreaterThan" not in mac_params(dict(mac[0], gate=0))


def test_vector_rate_rewards_register_blocking():
    from types import SimpleNamespace

    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot.synth import Synthesis

    fake = SimpleNamespace(
        types=SimpleNamespace(a="S", b="S", compute="S"), device=models.hardware("gfx1201")
    )
    rate = lambda tile: Synthesis.vector_rate(fake, {"ThreadTile": tile})  # noqa: E731
    assert rate([1, 2]) < rate([4, 4]) < rate([8, 8]) <= 1.0
    assert rate([16, 16]) > 0.99 and rate([16, 8]) < 0.7  # 64 LDS bytes per clock per CU


def test_narrow_read_kernels_serve_only_sizes_too_small_for_wide_reads():
    from types import SimpleNamespace

    from kintsugi.advisor.zeroshot.synth import Synthesis

    def limits(a, trans_a, trans_b):
        fake = SimpleNamespace(
            types=SimpleNamespace(a=a, b=a),
            logic_type={"TransposeA": trans_a, "TransposeB": trans_b},
        )
        return Synthesis.narrow_limits(fake)

    assert limits("H", False, False) == {0: 8}  # in NN, M leads A
    assert limits("H", False, True) == {0: 8, 1: 8}  # in NT, M leads A and N leads B
    assert limits("H", True, True) == {1: 8}  # in TT, N leads B
    assert limits("F8", True, False) == {0: 16, 1: 16}  # in TN nothing leads, so only tiny sizes


# --- the library-free MCP server -------------------------------------------------------------


def test_a_library_free_server_never_scans_the_logic_tree(tmp_path, monkeypatch):
    from kintsugi.advisor import corpus

    def refuse(*_args, **_kwargs):
        raise AssertionError("the logic tree was scanned")

    monkeypatch.setattr(corpus, "scan", refuse)
    monkeypatch.setattr(corpus, "match", refuse)
    server = Server(tmp_path, logic_root=str(tmp_path / "Tensile" / "Logic"), library_free=True)
    result = server.handlers.call("kintsugi_capabilities", {})
    assert result["no_existing_logic"] is True
    assert result["modes"]["library"]["source"] == "zero-shot"
    assert not result["modes"]["analytical"]["available"]
    for tool in ("kintsugi_find_logic", "kintsugi_rank_kernels"):
        with pytest.raises(InvalidArguments, match="reads no existing logic"):
            server.handlers.call(tool, {"description": "bf16 NN on gfx1201", "problems": ["8x8x8"]})


def test_a_zero_shot_build_takes_no_budget_or_cap(tmp_path):
    server = Server(tmp_path, library_free=True)
    result = server.handlers.call(
        "kintsugi_build_library",
        {"description": "an Origami library of bf16 for gfx1201", "max_kernels": 4},
    )
    assert "no kernel cap" in result["needs_input"][0]


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_zero_shot_types_come_from_the_generator_and_origami(tmp_path):
    server = Server(tmp_path, library_free=True)
    parsed = server.handlers.call(
        "kintsugi_parse_request",
        {
            "description": "Build an Origami library for gfx1201 for every data type you "
            "support, for any MNK"
        },
    )
    assert parsed["ready"] and parsed["source"] == "zero-shot"
    served = parsed["data_types"]["served"]
    assert {
        "f16->f16/f32",
        "bf16->bf16/f32",
        "i8->i32/i32",
        "f32->f32/f32",
        "f64->f64/f64",
        "f8->b8/f32",
        "b8->b8/f32",
        "f8xb8->b8/f32",
        "b8xf8->b8/f32",
        "f8->bf16/f32",
        "f8->f16/f32",
        "f16->f32/f32",
    } <= set(served)
    assert set(parsed["data_types"]["not_ranked_by_origami"]) == {
        "f32->f32/f32",
        "f64->f64/f64",
        "f32c->f32c/f32c",
        "f64c->f64c/f64c",
    }
    refused = {item["type"] for item in parsed["data_types"]["not_served"]}
    assert {"f32->f32/xf32", "fp4->f32/f32", "f8n->bf16/f32"} <= refused
    assert parsed["coverage"]["passes"], parsed["coverage"]["reasons"]


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_a_small_synthesis_is_library_free_and_loads(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge, synth

    scored = set()
    matrix, probe = scoring.RuntimeScorer.matrix, scoring.RuntimeScorer.probe

    def observe(self, solutions, problems, *args, **kwargs):
        scored.update(shapes.key(p) for p in problems)
        return matrix(self, solutions, problems, *args, **kwargs)

    def observe_probe(self, solution, problem):
        scored.add(shapes.key(problem))
        return probe(self, solution, problem)

    monkeypatch.setattr(scoring.RuntimeScorer, "matrix", observe)
    monkeypatch.setattr(scoring.RuntimeScorer, "probe", observe_probe)
    out = tmp_path / "lib"
    out.mkdir()
    with guard.LibraryFree(allowed_roots=[tmp_path]) as active:
        record = synth.synthesize(
            "gfx1201",
            "f16->f16/f32",
            "NN",
            out,
            progress=lambda _m: None,
            generations=1,
            offspring=8,
            limits={"extra_rounds": 0},
        )
    assert not active.violations
    assert record["kernel_family"]["family"] == "mi"
    assert record["outcome"] == "built", record.get("loader_check")
    # the hipBLASLt build's own logic check, chip-ID header included
    assert record["build_check"]["status"] == "accepted", record["build_check"]
    assert record["build_check"]["chip_id_failures"] == 0
    assert record["kernel_count"] >= 1
    assert record["selection_check"]["loss_reference"].startswith("the shortlist's best")
    assert record["selection_check"]["loss_of"].startswith("the kernel the runtime dispatches")
    assert "reasons" in record["selection_check"]
    sizes = json.loads(json.dumps(record["sizes"]))
    # The domain is the one a request can query without the sizes no kernel of this library
    # serves. Those sizes are its floor, which is what TensileLite answers for fp16 NN on this
    # target. One kernel family (16 x 16 x 16), a read of one element of A, and no kernel
    # without buffer loads (the default epilogue has a bias) or stores (the split needs them).
    domain = record["selection_check"]["domain"]
    floor = domain["floor"]
    # The library's own storage types and layout are stated here. The floor rebuilds the
    # expected domain below, so what it says of them is not taken from the record.
    assert floor["types"] == {"a": "H", "b": "H", "d": "H", "compute": "S"}
    assert floor["problem_type"] == {"TransposeA": False, "TransposeB": False}
    assert floor["kernels"] == [
        {
            "GlobalReadVectorWidthA": 1,
            "DepthU": 16,
            "MacroTile0": 16,
            "MacroTile1": 16,
            "BufferLoad": True,
            "BufferStore": True,
            "AssertFree0ElementMultiple": 1,
            "AssertFree1ElementMultiple": 1,
        }
    ]
    assert floor["no_kernel"] == [
        {
            "sizes": "every floor kernel fails a 32-bit buffer offset check (the load of A or "
            "B or the store of D); the floor kernels: DepthU 16 with macro tile 16 x 16",
            "rule": "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck",
            "why": "BufferLoad=0 does not support UseBias due to no suppress no load.; "
            "GlobalSplitU requires BufferStore (flat store workspace addressing not supported)",
            "api": "accepted",
        }
    ]
    assert domain == shapes.domain("gfx1201", "f16->f16/f32", floor=floor)
    # A read of one element raises no least size. Except for its floor, the domain is the
    # one a request can query, ceilings and all.
    assert shapes.unfloored(domain) == shapes.domain("gfx1201", "f16->f16/f32")
    assert {**shapes.unfloored(domain), "floor": floor} == domain
    assert record["selection_check"]["floor_breaches"] == []
    # The scorer reports no device memory, so the budget is the setting the test session records.
    assert sizes["memory"]["source"] == shapes.MEMORY_SETTING
    assert sizes["box"] == record["selection_check"]["domain"]["box"]
    assert sizes["compute_units"] == scoring.native_module()[0].hardware_profile("gfx1201")["N_CU"]
    reserved = set()
    for name in ("train", "unseen", "routing", "final_test"):
        split = {tuple(values) for values in sizes["splits"][name]}
        assert len(split) == sizes[name] and not split & reserved
        assert any(batch > 1 for m, n, k, batch in split)
        assert all(shapes.outside_reason(dict(zip(sizes["axes"], s)), sizes) is None for s in split)
        if name != "routing":  # Only MAC routing uses the routing sample.
            assert split <= scored
        reserved.update(split)
    last = record["rounds"][-1]
    assert len(last["worst_case_sizes"]) == last["worst_case_searched"]
    assert set(last["worst_case_sizes"]) <= scored
    assert all("batch" in s for s in last["worst_sizes"] + last["uncovered_sizes"])
    reserved.update(last["worst_case_sizes"])
    # The mode probe is no split member, and K = 0 is trained on and routed like any size.
    assert sizes["probes"] == [[1024, 1024, 1024, 1]]
    reserved.update(map(tuple, sizes["probes"]))
    assert {shapes.key(s) for s in challenge.synthesis_sizes(record)} == reserved
    assert scored <= reserved
    assert sizes["strata"][shapes.EPILOGUE_ONLY] == 32
    assert any(k == 0 for m, n, k, batch in scored)
    assert set(sizes["strata"]) | set(sizes["excluded_strata"]) == {"sobol", *shapes.STRATA}
    # Every split is counted by batch bucket, and half its Sobol sizes are single GEMMs.
    assert set(sizes["batch_buckets"]) == {"train", "unseen", "routing", "final_test"}
    for name, counts in sizes["batch_buckets"].items():
        assert list(counts) == list(shapes.BATCH_BUCKETS) and min(counts.values()) > 0
        assert sum(counts.values()) == sizes[name]
        if name != "train":
            assert abs(counts["1"] / sizes[name] - shapes.BATCH_SINGLE_SHARE) < 0.02
    # This device runs with uniform summation order off, so the host applies no task predicate
    # and its launch guard refuses the large batched grids of the kernels it selects.
    launch = record["host_launch"]
    assert launch["uniform_summation_order"] is False
    assert launch["kernel_sizes"]["refused"] == launch["kernel_sizes"]["unresolved"] == 0
    assert launch["kernel_sizes"]["launch_refused"] > 0
    assert launch["kernel_sizes"]["selected_above_limit"] == 0
    # every sampled size a kernel can serve is either covered or reported as uncovered
    uncovered = record["selection_check"]["uncovered"]
    assert set(uncovered) >= {"train", "unseen", "worst_case"}
    if any(uncovered[key] for key in ("train", "unseen", "worst_case")):
        assert not record["selection_check"]["passes"]
    assert (
        record["facility_location"]["value"]
        <= record["facility_location"]["upper_bound_same_size"] + 1e-12
    )
    assert len(list(out.glob("gfx1201_*.yaml"))) == 1
    # the job records which genes and domains were searched, and what the search produced
    table = record["search_space"]
    searched = table["parameters"]
    assert searched["sk"]["domain"] == [0, 3, 4, 5] and searched["sk"]["searched"]
    assert searched["dtl"]["searched"] is False and searched["dtl"]["probe"]
    # the modes the genomes asked for, and the modes their derived kernels carry
    for counted in ("requested", "derived"):
        assert set(table["usage"]["legal"]["sk"][counted]) >= {"0", "3", "4", "5"}
        assert sum(table["usage"]["selected"]["sk"][counted].values()) == record["kernel_count"]
    assert table["blind"]["classes"] <= table["blind"]["kernels"]
    assert record["feature_starting_kernels"]["legal"] > 0


def _summary(worst, p95, regime="balanced/compute/saturated"):
    item = {"sizes": 100, "mean": p95 / 2, "p95": p95, "worst": worst, "tail_mean_5pct": worst}
    return {"all": dict(item), "regimes": {regime: dict(item)}}


LIMITS = {"worst_loss": 0.05, "p95_loss": 0.03}


def test_certificate_fails_on_unseen_p95_above_limit():
    # A regime of unseen sizes with a uniform 4% throughput loss is within the 5% worst limit,
    # not within the 3% p95 limit.
    verdict = select.certificate_verdict(
        train=_summary(0.01, 0.01),
        unseen=_summary(0.04, 0.04),
        limits=LIMITS,
        uncovered={},
        sizes_above_limit=0,
    )
    assert not verdict["passes"]
    assert any("unseen sizes: p95" in reason for reason in verdict["reasons"])


def test_certificate_fails_on_training_loss_with_clean_unseen():
    verdict = select.certificate_verdict(
        train=_summary(0.20, 0.20),
        unseen=_summary(0.0, 0.0),
        limits=LIMITS,
        uncovered={},
        sizes_above_limit=0,
    )
    assert not verdict["passes"]
    assert any(reason.startswith("train sizes:") for reason in verdict["reasons"])


def test_certificate_fails_on_empty_splits_unserved_sizes_and_sizes_above_the_limit():
    clean = _summary(0.0, 0.0)
    assert select.certificate_verdict(
        train=clean, unseen=clean, limits=LIMITS, uncovered={"x": 0}, sizes_above_limit=0
    )["passes"]
    for kwargs in (
        {"unseen": {"all": None, "regimes": {}}},
        {"uncovered": {"unseen sizes (selected kernels)": 1}},
        {"sizes_above_limit": 3},
    ):
        arguments = dict(
            train=clean, unseen=clean, limits=LIMITS, uncovered={}, sizes_above_limit=0
        )
        arguments.update(kwargs)
        assert not select.certificate_verdict(**arguments)["passes"], kwargs


def test_minimum_cover_reports_a_bound_only_when_known():
    E = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    result = select.minimum_cover(E, 0.95)
    assert result["integer_status"] == "optimal"
    assert result["integer_kernels"] == 1
    assert result["integer_bound"] is not None and result["integer_bound"] <= 1 + 1e-9


def test_boundary_strata_cross_every_tiny_value_with_both_axes(shape_domain):
    strata = shapes.boundary_strata(3, 32, shape_domain)
    tiny_m = {s["m"] for s in strata if s["stratum"] == "tiny_m"}
    tiny_n = {s["n"] for s in strata if s["stratum"] == "tiny_n"}
    for value in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33):
        assert value in tiny_m and value in tiny_n, value


def test_exclude_drops_reserved_sizes():
    a = [dict(m=1, n=2, k=3, batch=b, stratum="x") for b in (1, 2)]
    assert shapes.exclude(a, [dict(a[1], stratum="y")]) == a[:1]
    # two sizes of one batch differ in their matrix dimensions
    b = [dict(m=m, n=n, k=k, batch=1, stratum="x") for m, n, k in ((1, 2, 3), (4, 5, 6))]
    assert shapes.exclude(b, [dict(m=4, n=5, k=6, batch=1, stratum="y")]) == b[:1]


def test_guard_denies_earlier_jobs_links_bytes_and_built_libraries(tmp_path):
    work = tmp_path / "work"
    earlier = work / "library-old"
    earlier.mkdir(parents=True)
    (earlier / "old.yaml").write_text("x: 1\n")
    denied = guard.existing_children(work)
    job = work / "library-new"
    job.mkdir()
    (job / "link.yaml").symlink_to(earlier / "old.yaml")
    rules = guard.LibraryFree(denied_roots=denied, allowed_roots=[work])
    assert rules.reason(earlier / "old.yaml")  # an earlier job inside the allowed work dir
    assert rules.reason(job / "link.yaml")  # a link into it
    assert rules.reason(os.fsencode(str(earlier / "old.yaml")))  # a byte path
    assert rules.reason(job / "TensileLibrary.dat")  # a built library name, even when allowed
    assert rules.reason(job / "x" / ".." / ".." / "library-old" / "old.yaml")
    assert rules.reason(job / "mine.yaml") is None


def test_old_scorer_modules_are_reported_unavailable(tmp_path):
    result = scoring.probe_native(str(tmp_path / "no-such-origami-score"), arch="gfxX")
    assert result["available"] is False and result["detail"]


FP16 = {
    "DataType": 4,
    "DestDataType": 4,
    "ComputeDataType": 0,
    "TransposeA": False,
    "TransposeB": False,
}


@needs_scorer
def test_zero_k_requests_are_scored_and_routed():
    """K = 0 still dispatches a kernel. The scorer ranks it and the pick is the first kernel
    of Origami's own order, on every device the scorer has a reference record for."""
    native, _ = scoring.native_module()
    # The first size is the K = 0 case of the hipBLASLt test suite (matmul_k0).
    found = [{"m": 4, "n": 4, "k": 0, "batch": 1}, {"m": 300, "n": 70, "k": 0, "batch": 5}]
    for arch in dict.fromkeys(str(record["arch"]) for record in native.reference_devices()):
        profile = scoring.profile(native, arch)
        instruction = scoring.largest_first(native.instructions(arch, profile.device)["Half"])[0]
        wave = int(profile.hardware["wavefront_size"])
        kernels = []
        for index, tiles in enumerate((1, 4)):
            kernel = scoring.one_wave(instruction[:3], wave)
            kernel.update(
                macroTile=[instruction[0] * tiles, instruction[1] * tiles, 1], index=index
            )
            kernels.append(kernel)
        for shape in found:
            for kernel in kernels:
                ranked = native.rank_latency(profile.native, FP16, kernel, shape)
                assert ranked["status"] == "ok" and np.isfinite(ranked["us"]), (arch, ranked)
        picks = native.rank_picks(profile.native, FP16, kernels, found, [[True] * 2] * 2)
        for column, shape in enumerate(found):
            order = native.rank_order(profile.native, FP16, kernels, shape)
            assert picks[column] == order[0][0], (arch, shape)


# --- the runtime's ranking, in Origami's own order and in the scorer's replay of it ----------


def _reference_profiles(native):
    """The profile of every architecture the scorer has a reference record for, on that
    record (the first it lists), whatever device record the environment names."""
    records = {}
    for record in native.reference_devices():
        records.setdefault(str(record["arch"]), dict(record))
    for arch, record in records.items():
        yield scoring.profile(native, arch, record)


def _half_kernel(native, profile, tile, depth, **fields):
    """A loader record of the profile's largest FP16 matrix instruction with a macro tile."""
    table = native.instructions(profile.arch, profile.device)
    instruction = scoring.largest_first(table["Half"])[0]
    kernel = scoring.one_wave(instruction[:3], int(profile.hardware["wavefront_size"]))
    kernel.update(macroTile=[tile[0], tile[1], 1], depthU=depth, **fields)
    return kernel


def _ranked(native, profile, kernels, shape):
    """``(indexes, latencies)`` of origami::rank_configs' order of ``kernels`` at ``shape``."""
    order = native.rank_order(profile.native, FP16, kernels, shape)
    return [int(index) for index, _ in order], [float(latency) for _, latency in order]


@needs_scorer
def test_origamis_order_ranks_rejected_kernels_by_tile_intensity():
    """Kernels Origami rejects follow the scored ones, by descending tile arithmetic intensity;
    the pick is the first kernel of that order the size admits."""
    native, _ = scoring.native_module()
    problem = {"m": 9, "n": 9, "k": 64, "batch": 1}
    tiles = [(64, 64), (128, 128), (32, 32)]  # tile intensities 32, 42.7 and 21.3 at depth 32
    for profile in _reference_profiles(native):

        def status(kernel, profile=profile):
            return native.rank_latency(profile.native, FP16, kernel, problem)

        # Without a matrix instruction a kernel ranks as a dot2 one, rejected above M = 2.
        rejected = [
            _half_kernel(native, profile, tile, 32, matrixInstruction=[], index=index)
            for index, tile in enumerate(tiles)
        ]
        assert [status(kernel)["status"] for kernel in rejected] == ["rejected"] * 3, profile.arch
        # with every kernel rejected the order is tile intensity, highest first
        assert _ranked(native, profile, rejected, problem)[0] == [1, 0, 2], profile.arch
        # scored kernels come first, by latency
        scored = [
            _half_kernel(native, profile, tile, 32, index=index) for index, tile in enumerate(tiles)
        ]
        found = [status(kernel) for kernel in scored[1:]]
        assert [item["status"] for item in found] == ["ok"] * 2, (profile.arch, found)
        assert found[0]["us"] != found[1]["us"], (profile.arch, found)
        faster = scored[1:][found[1]["us"] < found[0]["us"]]
        slower = scored[1:][found[1]["us"] > found[0]["us"]]
        # either library order gives the faster one, the slower one, then the rejected one
        assert _ranked(native, profile, [rejected[0], faster, slower], problem)[0] == [1, 2, 0]
        assert _ranked(native, profile, [rejected[0], slower, faster], problem)[0] == [2, 1, 0]
        picks = native.rank_picks(
            profile.native, FP16, rejected, [problem], [[True], [False], [True]]
        )
        assert list(picks) == [0], profile.arch  # kernel 1 ranks first but does not admit the size


@needs_scorer
def test_origamis_order_breaks_identical_tiles_by_occupancy():
    """Two copies of one tile at occupancies 2 and 1, in either order in the library. Where
    they score alike, the copy whose occupancy is nearest the grid's waves per compute unit
    ranks first and is picked, on the compute units of the device."""
    native, _ = scoring.native_module()
    # A device whose latency has no occupancy term of its own, at 64 and at 256 compute units.
    record = next(dict(d) for d in native.reference_devices() if d["arch"] == "gfx942")
    assert record["kind"] == "nominal"

    def first(units, m, n, occupancies, policy=None, **fields):
        """The occupancy ranked first, where it stands in the library, and the two scores."""
        device = dict(record, compute_units=units)
        profile = scoring.profile(native, record["arch"], device, policy)
        assert profile.compute_units == units
        pair = [
            _half_kernel(
                native, profile, (64, 64), 32, CUOccupancy=occupancy, index=index, **fields
            )
            for index, occupancy in enumerate(occupancies)
        ]
        shape = {"m": m, "n": n, "k": 1024, "batch": 1}
        alone = [native.rank_latency(profile.native, FP16, kernel, shape) for kernel in pair]
        assert [found["status"] for found in alone] == ["ok"] * 2, alone
        order, latency = _ranked(native, profile, pair, shape)
        assert sorted(order) == [0, 1]
        picks = native.rank_picks(profile.native, FP16, pair, [shape], [[True], [True]])
        assert list(picks) == [order[0]]
        return occupancies[order[0]], order[0], latency

    # A static Stream-K grid held to 33 compute units is the same grid at either occupancy,
    # so the two score alike although 100 tiles do not fit 64 compute units.
    capped = {"policy": {"num_cus": 33}, "tileProcessingStrategy": "StreamK"}
    capped["globalAccumulation"] = 4
    for occupancies in ((2, 1), (1, 2)):
        one = occupancies.index(1)
        # with one tile on 64 CUs the two score alike, and the occupancy-1 copy fits the grid better
        found = first(64, 64, 64, occupancies)
        assert found[:2] == (1, one) and found[2][0] == found[2][1], found
        # 100 tiles are two waves per CU on 64 CUs and still one on 256
        found = first(64, 640, 640, occupancies)
        assert found[:2] == (2, 1 - one), found
        found = first(256, 640, 640, occupancies)
        assert found[:2] == (1, one) and found[2][0] == found[2][1], found
        # the same with equal scores on both devices, where only the tie-break tells them apart
        found = first(64, 640, 640, occupancies, **capped)
        assert found[:2] == (2, 1 - one) and found[2][0] == found[2][1], found
        found = first(256, 640, 640, occupancies, **capped)
        assert found[:2] == (1, one) and found[2][0] == found[2][1], found


@needs_generator
@needs_scorer
@pytest.mark.parametrize("arch", pick_cases.DEVICES)
def test_the_scorers_order_and_picks_are_origamis_over_a_library(arch):
    """``RuntimeScorer.native_order`` and ``picks`` of 40 stored kernels. The order has every
    kernel once, the scored ones by the latency the scorer gives each alone, the rejected ones
    after. The pick from a sub-library, given in another order, is an index into the whole list."""
    rng = np.random.default_rng(5)
    scorer = pick_cases.synthesis(arch).scorer
    assert scorer.compute_units == models.HARDWARE[arch].compute_units
    solutions = []
    for index in range(40):
        mt0, mt1 = (int(v) for v in rng.choice([16, 32, 64, 128, 256], size=2))
        depth = int(rng.choice([32, 64, 128]))
        occupancy = int(rng.choice([1, 2]))
        solutions.append(pick_cases.kernel(arch, index, (mt0, mt1, depth), occupancy))
    # The loader's records, converted here, are what the scorer's order must have ranked.
    records = [scoring.loader_record(solution) for solution in solutions]
    for index, (record, solution) in enumerate(zip(records, solutions)):
        tile = [solution["MacroTile0"], solution["MacroTile1"]]
        assert (record["macroTile"][:2], record["depthU"]) == (tile, solution["DepthU"])
        assert (record["CUOccupancy"], record["index"]) == (solution["CUOccupancy"], index)
    sizes = ((1, 1024, 1024), (64, 64, 65536), (4096, 4096, 4096), (777, 33, 5000))
    found = [{"m": m, "n": n, "k": k, "batch": 1} for m, n, k in sizes]
    latency, _ = scorer.matrix(solutions, found)
    members = [int(k) for k in rng.permutation(len(solutions))[:17]]
    admitted = rng.random(latency.shape) < 0.7
    everywhere = scorer.picks(solutions, found, np.ones(latency.shape, dtype=bool))
    picks = scorer.picks(solutions, found, admitted, members)
    for column, shape in enumerate(found):
        order = scorer.native_order(solutions, shape)
        assert sorted(order) == list(range(len(solutions))), shape
        direct = scorer.native.rank_order(scorer.target, scorer.problem_type, records, shape)
        assert order == [int(index) for index, _ in direct], shape
        ranked = latency[order, column]
        scored = int(np.isfinite(ranked).sum())
        assert scored > 1 and np.isfinite(ranked[:scored]).all(), (shape, ranked.tolist())
        # ascending but for the ties Origami's tie-breaks reorder
        assert (np.diff(ranked[:scored]) > -1e-9).all(), (shape, ranked.tolist())
        assert everywhere[column] == order[0], (shape, order[:5])
        part = scorer.native_order([solutions[k] for k in members], shape)
        expected = next((members[i] for i in part if admitted[members[i], column]), -1)
        assert picks[column] == expected, (shape, [members[i] for i in part[:5]])
    # with one member admitted at each size, a different one each time, the pick is that member
    single = np.zeros(latency.shape, dtype=bool)
    single[members[: len(found)], np.arange(len(found))] = True
    assert scorer.picks(solutions, found, single, members).tolist() == members[: len(found)]


@needs_generator
@needs_scorer
@pytest.mark.parametrize("arch", pick_cases.DEVICES)
def test_identical_tiles_tie_break_on_occupancy_by_the_device_cu_count(arch):
    """Two stored kernels with one macro tile and occupancies 2 and 1 tie on latency while the
    tile grid fits the CUs; rank_configs then takes the occupancy nearest the grid's waves per
    CU, on the CU count of the device the scorer ranks on."""
    scorer = pick_cases.synthesis(arch).scorer
    cus = scorer.compute_units
    assert cus == models.HARDWARE[arch].compute_units
    occupancy = (2, 1)
    solutions = [
        pick_cases.kernel(arch, 10 + i, (64, 64, 32), occ) for i, occ in enumerate(occupancy)
    ]
    # 10 x 10 tiles, and exactly one tile per CU
    for m, n in ((640, 640), (64, 64 * cus)):
        shape = {"m": m, "n": n, "k": 1024, "batch": 1}
        latency, reasons = scorer.matrix(solutions, [shape])
        latency = latency[:, 0]
        assert np.isfinite(latency).all() and not reasons, (shape, reasons)
        native = scorer.native_order(solutions, shape)
        tiles = (m // 64) * (n // 64)
        tied = abs(latency[0] - latency[1]) < 1e-9
        need = min(max(math.ceil(tiles / cus), 1), 4)
        expected = sorted(
            (0, 1), key=lambda i: (0.0 if tied else latency[i], abs(occupancy[i] - need))
        )
        assert native == expected, (shape, latency.tolist())
        picks = scorer.picks(solutions, [shape], np.ones((2, 1), dtype=bool))
        assert picks.tolist() == [native[0]], shape
        if tiles <= cus:
            assert tied, (shape, latency.tolist())
            assert native[0] == 1  # one wave per CU, so occupancy 1


@needs_generator
@needs_scorer
@pytest.mark.parametrize("arch", pick_cases.DEVICES)
def test_zero_k_requests_are_admitted_scored_and_routed_by_the_scorer(arch):
    """K = 0 still dispatches a kernel. The scorer's own filter admits both requests to stored
    kernels, scores them and picks as Origami orders."""
    scorer = pick_cases.synthesis(arch).scorer
    assert scorer.compute_units == models.HARDWARE[arch].compute_units
    narrow = {"GlobalReadVectorWidthA": 1, "GlobalReadVectorWidthB": 1}
    solutions = [
        pick_cases.kernel(arch, index, (tile, tile, 32), **narrow)
        for index, tile in enumerate((16, 64))
    ]
    # The first size is the K = 0 case of the hipBLASLt test suite (matmul_k0).
    found = [{"m": 4, "n": 4, "k": 0, "batch": 1}, {"m": 300, "n": 70, "k": 0, "batch": 5}]
    latency, reasons = scorer.matrix(solutions, found)
    assert np.isfinite(latency).all() and not reasons, reasons
    assert scoring.admits(solutions, found, scorer.problem_type).all()
    admitted = scorer.admits(solutions, found)
    assert admitted.all()
    picks = scorer.picks(solutions, found, admitted)
    for column, shape in enumerate(found):
        assert picks[column] == scorer.native_order(solutions, shape)[0], shape
        assert latency[picks[column], column] <= latency[:, column].min() + 1e-9, shape


def test_mac_thread_tiles_must_be_multiples_of_the_vector_width():
    # The MAC writer walks a thread tile in ThreadTile//VectorWidth steps.
    from kintsugi.advisor.zeroshot.oracle import Oracle, problem_type
    from kintsugi.advisor.zeroshot.synth import mac_params, seed_genomes

    oracle = Oracle("gfx1201", problem_type("f32->f32/f32", "NT"))
    base = dict(seed_genomes("mac")[0], wg0=8, wg1=16, lsu=1, du=32, grvw=4, pgr=1, gate=0)
    good = oracle.derive(mac_params(dict(base, tt0=8, tt1=8, vw=4)))
    assert good.legal, good.reasons
    for tt0, tt1, vw in ((6, 6, 4), (6, 8, 4), (2, 3, 2)):
        bad = oracle.derive(mac_params(dict(base, tt0=tt0, tt1=tt1, vw=vw, grvw=vw)))
        assert not bad.legal
        assert any("multiple of VectorWidth" in reason for reason in bad.reasons), bad.reasons
