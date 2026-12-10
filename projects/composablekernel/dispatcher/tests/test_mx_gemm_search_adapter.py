#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the MX GEMM binding of the adaptive kernel search
(tile_engine/ops/gemm/mx_gemm_search.py), the driver's search mode and
--pairs (mx_gemm_full_benchmark.py), the build function's error records
(mx_gemm_utils.setup_multiple_mx_gemm_dispatchers) and the worker's search
options (run_one_mx_gemm_kernel.py). No GPU: builds are faked and the real
worker runs in-process on a numpy stand-in of the kernel library. Kernel
names come from the real codegen (--list-name)."""

import argparse
import contextlib
import io
import json
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

DISPATCHER_DIR = Path(__file__).resolve().parent.parent
GEMM_TE_DIR = DISPATCHER_DIR.parent / "tile_engine" / "ops" / "gemm"
MX_CONFIGS = GEMM_TE_DIR / "mx_gemm" / "configs"
for _p in (
    DISPATCHER_DIR / "python",
    DISPATCHER_DIR / "codegen",
    GEMM_TE_DIR,
    GEMM_TE_DIR.parent / "common",
):
    sys.path.insert(0, str(_p))

import adaptive_search as AS  # noqa: E402
import gemm_full_benchmark as gfb  # noqa: E402
import host_cache as HC  # noqa: E402
import mx_gemm_full_benchmark as mxd  # noqa: E402
import mx_gemm_search as MS  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402
import run_one_mx_gemm_kernel as W  # noqa: E402

TUNING_SWEEP = MX_CONFIGS / "comp_tdm_scheduled_tuning_gfx1250.json"


def _fitted_sweep():
    """The tuning sweep with its knobs in pipeline_tuning_config, whose shape traits
    are fitted to each problem (--shape-specialize), instead of tuning_config."""
    data = json.loads(TUNING_SWEEP.read_text())
    data["pipeline_tuning_config"] = data.pop("_pipeline_tuning_config")
    del data["tuning_config"]
    return data


SETTINGS = MX_CONFIGS / "search_settings_gfx1250_mx_tdm_scheduled.json"
# The first kernel of each tile_m, cluster size and split_b setting of the sweep.
CFGS = list(
    {
        (c.tile_m, c.tuning["cluster_dim"], c.tuning["split_b_lds_read"]): c
        for c in reversed(mx.expand_mx_sweep(TUNING_SWEEP, "gfx1250", dtype="fp4"))
    }.values()
)[::-1]
A, B, C, D = (c.name for c in CFGS[:4])
P1, P2 = {"M": 128, "N": 256, "K": 1024}, {"M": 256, "N": 128, "K": 2048}
K1, K2 = "128x256x1024", "256x128x2048"


class _Runner(mx.GpuMxGemmRunner):
    """GpuMxGemmRunner stand-in: the microscaled reference itself (negated
    when ``wrong``), reporting ``name`` as its kernel name."""

    def __init__(self, name, ms=1.0, wrong=False):
        self.dtype, self.arch = "fp4", "gfx1250"
        self._name, self._ms, self._wrong = name, ms, wrong

    @property
    def kernel_name(self):
        return self._name

    def run(self, prob, a, b, sa, sb):
        c = self.reference(
            mx.dequantize_fp4_packed(np.asarray(a), prob.K),
            mx.dequantize_fp4_packed(np.asarray(b), prob.K).T,
            sa,
            sb,
            prob,
        )
        if self._wrong:
            c = -c
        return mx.MxGemmResult(C=c, time_ms=self._ms, kernel_name=self._name)


_WORKER_LOCK = threading.Lock()  # sys.stdin and stdout are the process's


def _worker(payload: bytes) -> str:
    """The real worker main()'s output for ``payload``, run in-process."""
    out = io.StringIO()
    with _WORKER_LOCK:
        stdin, sys.stdin = sys.stdin, io.TextIOWrapper(io.BytesIO(payload))
        try:
            with contextlib.redirect_stdout(out):
                W.main()
        finally:
            sys.stdin = stdin
    return out.getvalue()


class _InProcess:
    """subprocess.Popen stand-in running the real worker main() in-process."""

    returncode = 0

    def __init__(self, tc):
        self.tc = tc

    def communicate(self, input=None, timeout=None):
        self.tc.payloads.append(json.loads(input))
        out = _worker(input)
        self.tc.outputs.extend(json.loads(ln) for ln in out.splitlines())
        return out.encode(), b""

    def kill(self):
        pass

    def poll(self):
        return 0


class Toolchain:
    """Fake build + GPU. ``fail``: names whose build fails; ``mislabel``: name
    -> the name its library reports; ``lat``: name -> ms; ``wrong``: names
    whose output is wrong. Preparations run the real worker in-process."""

    def __init__(
        self, tmp_path, monkeypatch, fail=(), mislabel=None, lat=None, wrong=()
    ):
        self.lib_dir = tmp_path / "libs"
        self.lib_dir.mkdir()
        self.fail, self.mislabel = set(fail), dict(mislabel or {})
        self.lat, self.wrong = dict(lat or {}), set(wrong)
        self.builds, self.payloads, self.outputs, self.prepares = [], [], [], []
        monkeypatch.setattr(W, "GpuMxGemmRunner", self.runner)
        monkeypatch.setattr(AS, "prepare_host_data", self.prepare)
        monkeypatch.setattr(
            gfb,
            "subprocess",
            SimpleNamespace(
                Popen=lambda *a, **kw: _InProcess(self),
                PIPE=subprocess.PIPE,
                DEVNULL=subprocess.DEVNULL,
                TimeoutExpired=subprocess.TimeoutExpired,
            ),
        )

    def build(
        self, cfgs, verbose=True, max_workers=None, *, errors=None, build_timeout=None
    ):
        self.builds.append({"configs": list(cfgs), "build_timeout": build_timeout})
        out = []
        for c in cfgs:
            if c.name in self.fail:
                errors[c.name] = "Compile failed:\nk.hpp:1:2: error: boom\nmore"
                out.append(None)
                continue
            lib = self.lib_dir / f"lib{c.name}.so"
            lib.write_text(self.mislabel.get(c.name, c.name))
            out.append(lib)
        return out

    def prepare(
        self, argv, env, payloads, limits, width, needs=None, memory=None, keeps=None
    ):
        self.prepares.append({k: json.loads(p) for k, p in payloads.items()})
        return {
            k: AS._prepared(0, _worker(p.encode()), 0.0, "")
            for k, p in payloads.items()
        }

    def runner(self, lib_path, dtype="fp8", arch=None):
        name = Path(lib_path).read_text()
        return _Runner(name, self.lat.get(name, 1.0), name in self.wrong)


@pytest.fixture(autouse=True)
def _own_host_lock(tmp_path, monkeypatch):
    """Each test's search takes the host lock in its own temp dir, sees 1 TiB
    of host memory, and its in-process workers leave the test process's
    oom_score_adj alone."""
    monkeypatch.setattr(AS, "HOST_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(AS, "host_memory", lambda: 1 << 40)
    monkeypatch.setattr(W, "OOM_SCORE_ADJ", str(tmp_path / "oom_score_adj"))
    W._inputs.clear()


def _args(**kw):
    a = dict(
        verify=False,
        verify_tol=0.02,
        batch_size=20,
        kernel_timeout=30,
        workers=3,
        dtype="fp4",
        init="grid",
        problems=None,
        pairs=None,
        max_kernels=0,
        max_instances=None,
        seed=None,
        shape_specialize=True,
        search_output_dir=None,
        arch="gfx1250",
    )
    a.update(kw)
    return argparse.Namespace(**a)


def _hooks(build):
    return MS.DriverHooks(
        build=build,
        measure=gfb.benchmark_on_devices,
        record=MS.mx_record,
        problem_key=gfb.problem_key,
        load_pairs=gfb.load_pair_list,
        build_reason=gfb.build_failure_summary,
    )


def _adapter(
    tmp_path, build, problems=(P1, P2), eligible=None, cache=None, timeout=None, **args
):
    eligible = eligible or [[A, B, C, D]] * len(problems)
    return MS.MxGemmSearchAdapter(
        _args(**args),
        _hooks(build),
        list(problems),
        CFGS,
        eligible,
        ["0"],
        (Path("worker.py"), {}),
        tmp_path / "out",
        {"arch": "gfx1250"},
        timeout,
        cache,
    )


def _req(problem, name, n):
    return AS.PairRequest(problem, name, name, f"{problem}:{n}", f"d{n}")


# ---------------------------------------------------------------- records


def _tuning_base(field, keys):
    """The tuning key a record field comes from (``cluster_dim_0`` -> ``cluster_dim``)."""
    if field in keys:
        return field
    base, _, index = field.rpartition("_")
    assert base in keys and index.isdigit(), field
    return base


def test_record_tuning_fields_are_the_extensions_keys():
    # A knob added to or renamed in the extension must reach the record, and
    # nothing else may: the record's tuning fields are the normalized tuning_keys.
    for cfg in CFGS:
        ext = mx.mx_pipeline_extension(cfg.pipeline)
        rec = MS.mx_record(cfg)
        tuning = set(rec) - set(MS.RECORD_FIELDS)
        # An alias of tuning_keys (comp_tdm_scheduled's edge, wide) is normalized
        # into the keys it stands for, so the record holds the normalized keys.
        keys = set(ext.normalize_tuning(None))
        assert {_tuning_base(f, keys) for f in tuning} == keys
        assert keys <= set(ext.tuning_keys)
        assert all(isinstance(v, (bool, int, float, str)) for v in rec.values()), rec
        assert (rec["cluster_dim_0"], rec["cluster_dim_1"]) == tuple(
            ext.normalize_tuning(cfg.tuning)["cluster_dim"][:2]
        )
    assert {MS.mx_record(c)["cluster_dim_0"] for c in CFGS} == {1, 2, 4}
    assert {MS.mx_record(c)["split_b_lds_read"] for c in CFGS} == {True, False}


def test_record_of_a_pipeline_without_extension_has_the_config_fields_only():
    cfg = replace(CFGS[0], pipeline="comp_tdm", tuning=None)
    assert mx.mx_pipeline_extension("comp_tdm") is None
    assert set(MS.mx_record(cfg)) == set(MS.RECORD_FIELDS)


def test_record_refuses_a_tuning_value_it_cannot_hold(monkeypatch):
    ext = SimpleNamespace(normalize_tuning=lambda t: {"nested": [[1, 2]]})
    monkeypatch.setattr(MS, "mx_pipeline_extension", lambda pipeline: ext)
    with pytest.raises(ValueError, match="nested"):
        MS.mx_record(CFGS[0])


def test_settings_cover_fields_are_record_fields():
    settings = AS.SearchSettings.from_json(SETTINGS)
    assert set(settings.warm_start.cover) <= set(MS.mx_record(CFGS[0]))
    assert settings.host_cache == AS.HostCacheSettings()


class _RecordsAdapter:
    """An OperationAdapter over real MX records whose builds and measurements
    are faked: each kernel builds, and its latency is its index."""

    def __init__(self, records):
        self.cands = [AS.Candidate(f"k{i}", f"k{i}", r, None) for i, r in enumerate(records)]

    def context(self):
        return {}

    def enumerate_eligible(self):
        return {K1: list(self.cands), K2: list(self.cands)}

    def build_missing(self, cands):
        return {c.artifact_key: AS.BuildResult(f"{c.artifact_key}.so") for c in cands}

    def measure_pairs(self, requests):
        return [AS.PairOutcome(r, "ok", 1.0 + int(r.kernel_name[1:])) for r in requests]

    confirm = measure_pairs


@pytest.mark.parametrize("dtype", ["fp4", "fp8"])
@pytest.mark.parametrize("arch", ["gfx1250", "gfx950"])
def test_search_runs_on_every_pipeline_of_the_ci_sweep(tmp_path, arch, dtype):
    configs = mx.expand_mx_sweep(MX_CONFIGS / f"bridge_ci_config_{arch}.json", arch,
                                 dtype=dtype)
    pipelines = {c.pipeline for c in configs}
    assert len(pipelines) > 1
    records = [MS.mx_record(c) for c in configs]
    settings = {"schema_version": 1, "strategy": "tpe", "trials_per_problem": 8,
                "batch_per_problem": 4, "new_builds_per_run": len(records),
                "warm_start": {"cover": "pipeline"}}
    assert len(records) > settings["trials_per_problem"]  # searched, not exhaustive
    co = AS.SearchCoordinator(_RecordsAdapter(records), settings, tmp_path / "pipeline")
    s = co.run()
    assert (s.status, s.error) == ("complete", "")
    assert all(p.strategy_name == "tpe" for p in co.problems)
    assert set(s.winners) == {K1, K2}
    # The shipped settings cover comp_tdm_scheduled knobs: no such kernel, no run.
    s = AS.SearchCoordinator(_RecordsAdapter(records), SETTINGS, tmp_path / "shipped").run()
    if "comp_tdm_scheduled" in pipelines:
        assert s.error == ""
    else:
        assert "no candidate" in s.error and "split_b_lds_read" in s.error


# ------------------------------------------------------- driver pairing


def test_eligible_kernels_are_the_fitted_pairs_with_distinct_records(
    tmp_path, monkeypatch
):
    # The candidates of a problem are the configs a full run fits to it, and
    # their records tell every kernel apart (SearchSpace.from_configs refuses
    # two equal records), the fitted shape traits included.
    problems = [{"M": 128, "N": 755712, "K": 128}, {"M": 200, "N": 300, "K": 1024}]
    build, pairs, dropped, _ = mxd.specialize_sweep(CFGS, problems)
    mxd.resolve_names(build, 4)
    ck_search = AS._ck_search()
    eligible = []
    for idx in pairs:
        names = [build[i].name for i in idx]
        assert len(set(names)) == len(names)
        records = [MS.mx_record(build[i]) for i in idx]
        if len(records) > 1:
            ck_search.SearchSpace.from_configs(records, name="p")
        eligible.append(names)
    tc = Toolchain(tmp_path, monkeypatch)
    ad = MS.MxGemmSearchAdapter(
        _args(),
        _hooks(tc.build),
        problems,
        build,
        eligible,
        ["0"],
        (Path("w.py"), {}),
        tmp_path / "out",
    )
    got = ad.enumerate_eligible()
    assert [[c.kernel_name for c in v] for v in got.values()] == eligible
    assert all(
        c.original_config is build[pairs[0][i]]
        for i, c in enumerate(got["128x755712x128"])
    )
    assert sum(dropped) + sum(map(len, pairs)) == len(CFGS) * len(problems)
    # The unaligned problem fits edge traits the aligned one does not need.
    edge = {
        (
            MS.mx_record(c.original_config)["edge_m"],
            MS.mx_record(c.original_config)["edge_n"],
        )
        for c in got["200x300x1024"]
    }
    assert (True, True) in edge


def test_pairs_file_selects_listed_kernels_and_drops_unused_configs(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({K2: [C, A], K1: "*"}))
    pairs = [[0, 1, 2], [0, 1, 2, 3]]
    problems, configs, out, unpaired = mxd.select_pairs(path, [P1, P2], CFGS, pairs)
    assert problems == [P1, P2]
    assert [c.name for c in configs] == [A, B, C]
    assert [[configs[i].name for i in idx] for idx in out] == [[A, B, C], [A, C]]
    assert unpaired == 0
    path.write_text(json.dumps({K1: [D]}))
    assert mxd.select_pairs(path, [P1, P2], CFGS, pairs)[3] == 1  # D is not P1's
    path.write_text(json.dumps({"1x2x3": "*"}))
    with pytest.raises(ValueError, match="1 problems this run does not have"):
        mxd.select_pairs(path, [P1, P2], CFGS, pairs)
    path.write_text(json.dumps({K1: ["mx_gemm_nope"]}))
    with pytest.raises(ValueError, match="1 kernels this run does not have"):
        mxd.select_pairs(path, [P1, P2], CFGS, pairs)


# ------------------------------------------------------------ adapter


def test_builds_take_the_mx_configs_and_failures_are_compile_errors(
    tmp_path, monkeypatch
):
    tc = Toolchain(tmp_path, monkeypatch, fail={B}, lat={A: 2.0, C: 1.0})
    ad = _adapter(tmp_path, tc.build, timeout=300)
    res = ad.build_missing([ad.cands[n] for n in (A, B, C)])
    (call,) = tc.builds
    assert call["configs"] == CFGS[:3] and call["build_timeout"] == 300
    assert res[B] == AS.BuildResult(None, "Compile failed: k.hpp:1:2: error: boom")
    out = ad.measure_pairs([_req(K1, A, 1), _req(K1, B, 2), _req(K2, C, 3)])
    assert [(o.request.kernel_name, o.status, o.latency_ms) for o in out] == [
        (A, "ok", 2.0),
        (B, "compile_error", None),
        (C, "ok", 1.0),
    ]
    want = {
        "dtype": "fp4",
        "init": "grid",
        "arch": "gfx1250",
        "check_identity": True,
        "search_host_data": True,
        "verify": True,
    }
    assert {k: tc.payloads[0].get(k) for k in want} == want
    assert all(len(p["items"]) == 1 for p in tc.payloads)
    assert all(r["verified"] is True for r in tc.outputs)


def test_identity_mismatch_and_wrong_output_are_run_and_numeric_failures(
    tmp_path, monkeypatch
):
    tc = Toolchain(tmp_path, monkeypatch, mislabel={A: C}, wrong={B})
    ad = _adapter(tmp_path, tc.build)
    ad.build_missing([ad.cands[n] for n in (A, B, C)])
    a, b, c = ad.measure_pairs([_req(K1, A, 1), _req(K1, B, 2), _req(K2, C, 3)])
    assert a.status == "run_error" and "identity mismatch" in a.diag, a
    assert b.status == "numeric_fail", b
    assert c.status == "ok", c


def test_preparation_and_calls_use_the_runs_dtype_and_init(tmp_path, monkeypatch):
    # The preparation stores the problem's inputs and reference under the
    # run's dtype and init; the calls then read that entry, with unchanged
    # outcomes.
    tc = Toolchain(tmp_path, monkeypatch)
    with HC.HostCache(parent=tmp_path) as cache:
        ad = _adapter(tmp_path, tc.build, cache=cache, init="trig")
        ad.build_missing([ad.cands[n] for n in (A, B)])
        out = ad.measure_pairs([_req(K1, A, 1), _req(K1, B, 2)])
        assert [o.status for o in out] == ["ok", "ok"]
        ((key, payload),) = tc.prepares[0].items()
        assert key == K1 and payload["prepare"] is True
        assert (payload["dtype"], payload["init"], payload["arch"]) == (
            "fp4",
            "trig",
            "gfx1250",
        )
        assert all(
            p["host_cache"] == cache.spec and p["init"] == "trig" for p in tc.payloads
        )
        free = HC.usage(cache.dir)
    disk = __import__("shutil").disk_usage(tmp_path)
    if disk.free > HC.MIN_FREE_FRACTION * disk.total:
        assert free[0] == 1  # one entry, stored by the preparation


def test_search_run_confirms_the_fastest_kernel_of_each_problem(tmp_path, monkeypatch):
    # The whole coordinator on the fakes, with the committed cover fields: the
    # fastest correct kernel of each problem is its confirmed winner, a wrong
    # one never is, and winners.json is a --pairs file of this run.
    lat = {c.name: 2.0 + i for i, c in enumerate(CFGS)}
    lat[B], lat[C] = 0.5, 0.4
    tc = Toolchain(tmp_path, monkeypatch, lat=lat, wrong={C})
    names = [c.name for c in CFGS]
    settings = AS.SearchSettings.from_json(
        {
            "schema_version": 1,
            "strategy": "tpe",
            "trials_per_problem": len(names),
            "new_builds_per_run": len(names),
            "batch_per_problem": 4,
            "warm_start": {"cover": ["split_b_lds_read", "cluster_dim_0"]},
            "host_cache": {"dir": str(tmp_path)},
        }
    )
    out = tmp_path / "run"
    args = _args(search_output_dir=str(out))
    assert (
        MS.run_mx_gemm_search(
            args,
            settings,
            _hooks(tc.build),
            problems=[P1, P2],
            configs=CFGS,
            eligible=[names, names],
            devices=["0"],
            worker=(Path("w.py"), {}),
            context={"arch": "gfx1250"},
        )
        == 0
    )
    winners = json.loads((out / "winners.json").read_text())
    assert winners == {K1: [B], K2: [B]}
    assert gfb.load_pair_list(out / "winners.json") == winners
    assert all(p["dtype"] == "fp4" for p in tc.payloads)


def test_context_names_the_mx_inputs_and_is_json(tmp_path, monkeypatch):
    tc = Toolchain(tmp_path, monkeypatch)
    ad = _adapter(
        tmp_path,
        tc.build,
        problems=(P1, P2, P1),
        max_instances=50,
        seed=3,
        eligible=[[A, B], [B, C], [D]],
    )
    ctx = ad.context()
    assert (ctx["arch"], ctx["dtype"], ctx["init"]) == ("gfx1250", "fp4", "grid")
    assert ctx["measurement"]["batch_size"] == 1 and ctx["measurement"]["verify"]
    assert ctx["shape_specialize"] is True
    assert any("searched once" in n for n in ctx["domain_notes"])
    assert any("--max-instances 50" in n for n in ctx["domain_notes"])
    json.dumps(ctx, allow_nan=False)


def test_host_entry_and_compute_bytes():
    p = {"M": 128, "N": 755712, "K": 128}
    entry = MS.mx_host_entry_bytes(p, "fp4")
    assert entry == (128 + 755712) * 64 + (128 + 755712) * 4 + 2 * 128 * 755712
    assert MS.mx_host_entry_bytes(p, "fp8") - entry == (128 + 755712) * 64
    assert MS.mx_host_compute_bytes(p, "fp4") > entry + 28 * (128 + 755712) * 128


# -------------------------------------------------------------- CLI


def test_search_options_refuse_compile_only_and_need_both_paths(tmp_path):
    args = argparse.Namespace(
        search_config=str(SETTINGS),
        search_output_dir=str(tmp_path / "run"),
        compile_only=True,
    )
    with pytest.raises(MS.SettingsError, match="--compile-only"):
        MS.check_search_options(args)
    args.compile_only = False
    assert MS.check_search_options(args).strategy == "tpe"
    args.search_output_dir = None
    with pytest.raises(MS.SettingsError, match="go together"):
        MS.check_search_options(args)


def _sweep(tmp_path):
    data = _fitted_sweep()
    tile = data["tile_config"]
    tile["tile_m"]["values"], tile["tile_k"]["values"] = [128], [512]
    tuning = data["pipeline_tuning_config"]["comp_tdm_scheduled"]
    # P1 is one tile tall: only c1x1 runs it.
    tuning["cluster_dim"]["values"] = [[4, 4], [1, 1]]
    tuning["gl2_prefetch_distance"]["values"] = [4]
    tuning["interleave_lds_regions"]["values"] = [True]
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(data))
    problems = tmp_path / "problems.json"
    problems.write_text(json.dumps({"problems": [P1, {"M": 200, "N": 300, "K": 1024}]}))
    return path, problems


def _main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mx_gemm_full_benchmark.py", *argv])
    return mxd.main()


def test_search_mode_skips_the_full_build_and_passes_the_fitted_pairs(
    tmp_path, monkeypatch
):
    sweep, problems = _sweep(tmp_path)
    got = {}

    def run_search(args, settings, arch, paths, probs, configs, pairs, devices, worker):
        got.update(
            arch=arch,
            problems=probs,
            configs=configs,
            pairs=pairs,
            worker=worker,
            settings=settings,
        )
        return 0

    def no_build(*a, **kw):
        raise AssertionError("the full build ran")

    monkeypatch.setattr(mxd, "run_search", run_search)
    monkeypatch.setattr(mxd, "setup_multiple_mx_gemm_dispatchers", no_build)
    assert (
        _main(
            monkeypatch,
            [
                str(sweep),
                "--shape-specialize",
                "--arch",
                "gfx1250",
                "--problems",
                str(problems),
                "--devices",
                "0,",
                "--search-config",
                str(SETTINGS),
                "--search-output-dir",
                str(tmp_path / "run"),
            ],
        )
        == 0
    )
    assert got["arch"] == "gfx1250" and len(got["problems"]) == 2
    want = mxd.specialize_sweep(
        mx.expand_mx_sweep(sweep, "gfx1250", dtype="fp4"), got["problems"]
    )
    assert [c.name for c in got["configs"]] == [c.name for c in want[0]]
    assert got["pairs"] == want[1]
    assert got["worker"][0].name == "run_one_mx_gemm_kernel.py"
    assert "GEMM_PYPATH" in got["worker"][1]


def test_search_mode_rejects_compile_only_before_any_work(
    tmp_path, monkeypatch, capsys
):
    sweep, problems = _sweep(tmp_path)
    monkeypatch.setattr(
        mxd, "expand_mx_sweep", lambda *a, **kw: pytest.fail("expanded")
    )
    with pytest.raises(SystemExit) as e:
        _main(
            monkeypatch,
            [
                str(sweep),
                "--shape-specialize",
                "--arch",
                "gfx1250",
                "--problems",
                str(problems),
                "--compile-only",
                "--search-config",
                str(SETTINGS),
                "--search-output-dir",
                str(tmp_path / "run"),
            ],
        )
    assert e.value.code == 2
    assert "--compile-only" in capsys.readouterr().err


def test_pairs_replay_rejects_csv_pointing_to_winners(tmp_path, monkeypatch, capsys):
    winners = tmp_path / "winners.json"
    original = json.dumps({K1: [A]})
    winners.write_text(original)
    csv = tmp_path / "recheck.csv"
    csv.symlink_to(winners)
    monkeypatch.setattr(mxd, "_get_arch", lambda: pytest.fail("started device detection"))

    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, ["--pairs", str(winners), "--csv", str(csv)])
    assert exc.value.code == 2
    assert "--pairs and --csv" in capsys.readouterr().err
    assert winners.read_text() == original


def test_pairs_run_builds_and_measures_only_the_listed_pairs(tmp_path, monkeypatch):
    sweep, problems = _sweep(tmp_path)
    configs = mx.expand_mx_sweep(sweep, "gfx1250", dtype="fp4")
    fitted, pairs, _, _ = mxd.specialize_sweep(
        configs, json.loads(problems.read_text())["problems"]
    )
    pick = fitted[pairs[0][1]].name
    listed = tmp_path / "winners.json"
    listed.write_text(json.dumps({K1: [pick]}))
    built, measured = [], {}

    def build(cfgs, output_dir=None, gfx_arch=None, max_workers=None):
        built.extend(c.name for c in cfgs)
        lib = tmp_path / "lib.so"
        lib.write_text("x")
        return [lib for _ in cfgs]

    def bench(probs, prs, kernels, devices, args, *rest, extra=None):
        measured.update(
            problems=probs,
            pairs=[list(p) for p in prs],
            extra=extra,
            kernels=[c.name for c, _ in kernels],
        )
        return {"failures": 0, "skipped": 0}

    monkeypatch.setattr(mxd, "setup_multiple_mx_gemm_dispatchers", build)
    monkeypatch.setattr(gfb, "benchmark_on_devices", bench)
    monkeypatch.setattr(gfb, "print_summary", lambda *a, **kw: None)
    assert (
        _main(
            monkeypatch,
            [
                str(sweep),
                "--shape-specialize",
                "--arch",
                "gfx1250",
                "--problems",
                str(problems),
                "--devices",
                "0,",
                "--pairs",
                str(listed),
                "--csv",
                str(tmp_path / "out.csv"),
            ],
        )
        == 0
    )
    assert built == [pick]
    assert measured["problems"] == [P1] and measured["pairs"] == [[0]]
    assert measured["kernels"] == [pick]
    assert measured["extra"] == {"dtype": "fp4", "arch": "gfx1250", "init": "grid"}


# --------------------------------------------------------- build function


def test_build_step_records_failures_and_timeouts():
    errors = {}
    fail = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('x.hpp:3: error: bad'); sys.exit(1)",
    ]
    assert mx._step(fail, 30, "Compile", errors, "k1") is False
    assert errors["k1"] == "Compile failed:\nx.hpp:3: error: bad"
    assert gfb.build_failure_summary(errors["k1"]).startswith("Compile failed")
    slow = [sys.executable, "-c", "import time; time.sleep(5)"]
    assert mx._step(slow, 0.2, "Codegen", errors, "k2") is False
    assert errors["k2"] == "Codegen failed: timed out after 0.2 s"
    assert mx._step([sys.executable, "-c", "pass"], 30, "Compile", None, "k3") is True


def test_build_function_passes_the_timeout_and_records_errors(tmp_path, monkeypatch):
    seen = []

    def gen(cfg, headers_dir, timeout=None, errors=None):
        seen.append(("gen", timeout))
        errors[cfg.name] = "Codegen failed: no x.hpp written"
        return None

    monkeypatch.setattr(mx, "_generate_kernel", gen)
    errors = {}
    out = mx.setup_multiple_mx_gemm_dispatchers(
        CFGS[:2],
        output_dir=tmp_path,
        gfx_arch="gfx1250",
        max_workers=2,
        errors=errors,
        build_timeout=77,
    )
    assert out == [None, None]
    assert seen == [("gen", 77)] * 2
    assert set(errors) == {A, B}


# ------------------------------------------------------------- worker


@pytest.mark.parametrize("last", [4.5, 5.0, np.inf, np.nan])
def test_search_verification_matches_plain_mx(monkeypatch, capsys, last):
    ref = np.full((5, 4), 4, dtype=np.float16)
    got = ref.copy()
    got[-1, -1] = last
    runner = _Runner(A)
    monkeypatch.setattr(runner, "reference", lambda *args: ref)
    monkeypatch.setattr(runner, "run", lambda *args: mx.MxGemmResult(got, 1.0, A))
    monkeypatch.setattr(W, "GpuMxGemmRunner", lambda *args, **kw: runner)
    monkeypatch.setattr(W, "ROWS_BLOCK", 8)  # two rows per block; error in the last
    item = {"problem": {"M": 5, "N": 4, "K": 32}, "so_path": "fake", "kernel_name": A}
    tol = 0.125
    expected = abs(last - 4.0) / 4.0
    for search in (False, True):
        W._run_one(0, item, "fp4", "gfx1250", True, tol, search=search)
        out = json.loads(capsys.readouterr().out)
        assert out["ok"]
        np.testing.assert_equal(out["max_rel"], expected)  # includes NaN
        assert out["verified"] == (expected <= tol)


def test_worker_refuses_a_library_of_another_kernel(monkeypatch, tmp_path, capsys):
    lib = tmp_path / "lib.so"
    lib.write_text(B)
    monkeypatch.setattr(W, "GpuMxGemmRunner", lambda path, dtype, arch=None: _Runner(B))
    item = {"so_path": str(lib), "kernel_name": A, "problem": P1}
    W._run_one(0, item, "fp4", "gfx1250", True, 0.02, check_identity=True, search=True)
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["error"] == (
        f"RuntimeError: identity mismatch: the library reports {B!r}, requested {A!r}"
    )
    W._run_one(0, item, "fp4", "gfx1250", True, 0.02)  # not asked: runs
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["verified"] is True


def test_worker_search_host_data_matches_the_plain_inputs(tmp_path):
    # A search's cached inputs and reference are the ones a plain run uses.
    prob = mx.MxGemmProblem(64, 96, 256)
    codec = W._HostCodec("fp4", "gfx1250")
    for init in ("grid", "trig"):
        host = W._search_host_data(codec, prob, init)
        plain = W._inputs_for(codec, prob, init)
        for k, i in (("a", 2), ("b", 3), ("sa", 4), ("sb", 5)):
            assert np.array_equal(host[k], plain[i]), (init, k)
        ref = W._reference(codec, prob, plain)
        assert host["ref"].dtype == np.float16 and np.array_equal(host["ref"], ref)
        assert float(host["denom"]) == float(np.max(np.abs(ref.astype(np.float32))))


def test_worker_prepare_reads_the_dtype_from_the_payload_or_the_kernel_name(
    tmp_path, monkeypatch, capsys
):
    got = []
    monkeypatch.setattr(
        W,
        "_host_data",
        lambda codec, prob, init, spec, prepare=False: got.append(
            (codec.dtype, init, prepare)
        )
        or True,
    )
    W._prepare({"problem": P1, "kernel_name": A, "host_cache": {}, "init": "trig"})
    W._prepare({"problem": P1, "kernel_name": A, "dtype": "fp4"})
    assert got == [("fp4", "trig", True), ("fp4", "grid", True)]
    assert [json.loads(ln) for ln in capsys.readouterr().out.splitlines()] == [
        {"ok": True, "stored": True}
    ] * 2
    assert W._dtype_of(A) == "fp4" and W._dtype_of("gemm_fp16_x") is None
