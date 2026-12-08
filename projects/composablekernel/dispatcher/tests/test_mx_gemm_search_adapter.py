"""Tests for --pairs (mx_gemm_full_benchmark.py), the build function's error
records (mx_gemm_utils.setup_multiple_mx_gemm_dispatchers) and the worker's
search options (run_one_mx_gemm_kernel.py). No GPU: builds are faked and the
real worker runs in-process on a numpy stand-in of the kernel library. Kernel
names come from the real codegen (--list-name)."""

import json
import sys
from pathlib import Path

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
import gemm_full_benchmark as gfb  # noqa: E402
import mx_gemm_full_benchmark as mxd  # noqa: E402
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


@pytest.fixture(autouse=True)
def _fresh_worker(tmp_path, monkeypatch):
    """In-process workers leave the test process's oom_score_adj alone and
    compute their inputs afresh in each test."""
    monkeypatch.setattr(W, "OOM_SCORE_ADJ", str(tmp_path / "oom_score_adj"))
    W._inputs.clear()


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
