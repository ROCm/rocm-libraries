# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The per-arch attention scripts' command lines on rocke-attention-bench
(``benchmarks.common.attention_legacy_cli``). The harness is replaced by a stub
that records the spec list and options each run hands it; no GPU, no torch."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from benchmarks.common import attention_legacy_cli as L
from benchmarks.common import attention_spec_convert as C

BENCHMARKS = C.BENCHMARKS


class _Harness:
    def __init__(self, rc: int = 0):
        self.rc = rc
        self.runs: list[tuple[dict, list[str]]] = []

    def __call__(self, argv):
        doc = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        self.runs.append((doc, list(argv[1:])))
        return self.rc

    @property
    def only(self):
        assert len(self.runs) == 1, self.runs
        return self.runs[0]


def _option(argv, flag):
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def _committed(name):
    return json.loads((C.SPECS_DIR / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------- wrappers


_WRAPPERS = {
    "gfx942/attention/decode/benchmark_decode_live.py": 'decode_main("gfx942")',
    "gfx950/attention/decode/benchmark_decode_live.py": 'decode_main("gfx950")',
    "gfx942/attention/prefill/benchmark_prefill2d_live.py": 'prefill2d_main("gfx942")',
    "gfx950/attention/prefill/benchmark_prefill2d_live.py": 'prefill2d_main("gfx950")',
    "gfx1250/attention/prefill/benchmark_prefill2d_live.py": 'prefill2d_main("gfx1250")',
    "gfx942/attention/prefill/benchmark_dense_prefill_live.py": 'dense_main("gfx942")',
    "gfx950/attention/prefill/benchmark_dense_prefill_live.py": 'dense_main("gfx950")',
    "gfx1151/attention/benchmark_sdpa.py": "sdpa_main()",
}


@pytest.mark.parametrize("path,call", sorted(_WRAPPERS.items()))
def test_each_script_is_a_wrapper_over_its_entry_point(path, call):
    tree = ast.parse((BENCHMARKS / path).read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "benchmarks.common.attention_legacy_cli"
        for alias in node.names
    }
    assert imports == {call.split("(")[0]}
    want = ast.unparse(ast.parse(f"sys.exit({call})"))
    assert want in ast.unparse(tree)


# ----------------------------------------------------------------- decode


def test_decode_defaults_run_the_committed_list_over_the_cu_sweep():
    h = _Harness()
    assert L.decode_main("gfx950", [], run_bench=h) == 0
    doc, argv = h.only
    assert doc["specs"] == _committed("decode_gfx950.json")["specs"]
    assert _option(argv, "--num-cus") == ["30,60,80,120,152,304"]
    assert _option(argv, "--baseline") == [L.AITER_UA, L.TORCH_SDPA]
    assert _option(argv, "--arch") == ["gfx950"]
    assert _option(argv, "--direction") == ["fwd"]
    assert _option(argv, "--iters") == ["50"]
    assert _option(argv, "--warmup") == ["10"]


def test_decode_overrides_edit_every_spec():
    h = _Harness()
    argv = ["--limit", "3", "--dtype", "fp16", "--batch", "4", "--softcap", "30"]
    L.decode_main("gfx942", [*argv, "--flydsl"], run_bench=h)
    doc, argv = h.only
    assert len(doc["specs"]) == 3
    for spec in doc["specs"]:
        assert (spec["dtype"], spec["batch"], spec["softcap"]) == ("fp16", 4, 30.0)
    assert L.FLYDSL in _option(argv, "--baseline")
    assert _option(argv, "--num-cus") == ["30,60,80,120"]


def test_decode_shapes_files_are_converted():
    h = _Harness()
    shapes = BENCHMARKS / "gfx950/attention/decode/decode_shapes.json"
    L.decode_main("gfx950", ["--shapes", str(shapes)], run_bench=h)
    doc, _ = h.only
    assert doc["specs"] == C.decode_specs([shapes], arch="gfx950").to_json()["specs"]


@pytest.mark.parametrize(
    "argv,reason",
    [
        (["--cap-blocks", "1024"], "sizes the paged pool"),
        (["--qq-bias"], "QQ bias"),
        (["--alibi"], "ALiBi"),
    ],
)
def test_decode_refuses_flags_without_an_equivalent(argv, reason, capsys):
    h = _Harness()
    with pytest.raises(SystemExit) as exc:
        L.decode_main("gfx950", argv, run_bench=h)
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err
    assert not h.runs


def test_old_defaults_of_refused_flags_are_accepted():
    h = _Harness()
    L.decode_main("gfx950", ["--cap-blocks", str(L.CAP_BLOCKS)], run_bench=h)
    assert len(h.runs) == 1


def test_bench_args_pass_through_and_the_harness_status_is_returned():
    h = _Harness(rc=3)
    rc = L.decode_main(
        "gfx950", ["--bench-arg=--list-only", "--output-json", "/x.json"], run_bench=h
    )
    assert rc == 3
    _, argv = h.only
    assert argv[-1] == "--list-only"
    assert _option(argv, "--summary") == ["/x.json"]


# -------------------------------------------------------------- prefill2d


def test_prefill2d_variants_are_pinned_copies_of_each_spec():
    h = _Harness()
    L.prefill2d_main("gfx950", ["--limit", "2"], run_bench=h)
    doc, argv = h.only
    pins = C.prefill2d_variant_pins("gfx950")
    base = [
        s
        for s in _committed("ua_prefill_gfx950.json")["specs"]
        if s.get("dtype") == "bf16"
    ][:2]
    assert [s["id"] for s in doc["specs"]] == [
        f"{b['id']}/{v}" for b in base for v in ("prod", "combo", "fallback")
    ]
    by_id = {b["id"]: b for b in base}
    for spec in doc["specs"]:
        variant = spec["labels"]["variant"]
        source = by_id[spec["id"].rsplit("/", 1)[0]]
        assert spec.get("expert") == C.prefill2d_variant_pin("gfx950", variant, source)
        if pins[variant] is not None:
            assert {k: spec["expert"][k] for k in pins[variant]} == pins[variant]
    assert doc["specs"][1]["expert"]["knobs"]["use_transposed_scalar_state"]
    assert _option(argv, "--baseline") == [L.AITER_UA_2D, L.TORCH_SDPA]
    assert _option(argv, "--num-cus") == ["256"]


def test_prefill2d_gfx942_bf16_leaves_out_the_fp16_only_combo():
    h = _Harness()
    L.prefill2d_main("gfx942", ["--limit", "1"], run_bench=h)
    doc, _ = h.only
    assert [s["labels"]["variant"] for s in doc["specs"]] == ["prod", "fallback"]


def test_prefill2d_dtype_stride_and_limit_select_in_the_script_order():
    h = _Harness()
    L.prefill2d_main(
        "gfx950", ["--variants", "prod", "--stride", "3", "--limit", "4"], run_bench=h
    )
    doc, _ = h.only
    bf16 = [
        s
        for s in _committed("ua_prefill_gfx950.json")["specs"]
        if s.get("dtype") == "bf16"
    ]
    assert [s["id"] for s in doc["specs"]] == [s["id"] for s in bf16[::3][:4]]


def test_prefill2d_sweep_is_a_second_harness_run_with_its_own_summary():
    h = _Harness()
    L.prefill2d_main(
        "gfx942",
        ["--variants", "prod", "sweep", "--sweep-level", "full", "--sweep-limit", "5"],
        run_bench=h,
    )
    L.prefill2d_main(
        "gfx942",
        ["--variants", "prod", "sweep", "--output-json", "/o/s.json"],
        run_bench=h,
    )
    (_, pinned), (_, sweep), (_, pinned2), (_, sweep2) = h.runs
    assert "--mode" not in pinned
    assert _option(sweep, "--mode") == ["sweep"]
    assert _option(sweep, "--sweep-level") == ["full"]
    assert _option(sweep, "--sweep-limit") == ["5"]
    # the pinned run already timed the baselines
    assert _option(pinned, "--baseline") and not _option(sweep, "--baseline")
    assert _option(pinned2, "--summary") == ["/o/s.json"]
    assert _option(sweep2, "--summary") == ["/o/s.sweep.json"]


@pytest.mark.parametrize("variant", sorted(C.PREFILL2D_DROPPED_VARIANTS))
def test_prefill2d_dropped_variants_are_refused_with_the_reason(variant, capsys):
    with pytest.raises(SystemExit) as exc:
        L.prefill2d_main("gfx950", ["--variants", variant], run_bench=_Harness())
    assert exc.value.code == 2
    assert C.PREFILL2D_DROPPED_VARIANTS[variant] in capsys.readouterr().err


def test_prefill2d_gfx1250_baselines():
    h = _Harness()
    L.prefill2d_main("gfx1250", ["--limit", "1"], run_bench=h)
    L.prefill2d_main("gfx1250", ["--limit", "1", "--skip-triton"], run_bench=h)
    (_, both), (_, skip) = h.runs
    assert _option(both, "--baseline") == [L.FLYDSL_GFX1250, L.AITER_UA_2D]
    assert _option(skip, "--baseline") == [L.FLYDSL_GFX1250]


@pytest.mark.parametrize(
    "argv", [["--tol", "0.1"], ["--compile-backend", "hipcc"], ["--sweep-seed", "1"]]
)
def test_prefill2d_refuses_flags_without_an_equivalent(argv):
    with pytest.raises(SystemExit) as exc:
        L.prefill2d_main("gfx950", argv, run_bench=_Harness())
    assert exc.value.code == 2


# ------------------------------------------------------------------ dense


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_defaults_run_mode_all_pinned_as_committed(arch):
    h = _Harness()
    L.dense_main(arch, [], run_bench=h)
    doc, argv = h.only
    want = C.dense_prefill_specs(arch, pins=C.DENSE_PINS[arch]).to_json()
    assert doc["specs"] == want["specs"]
    assert "--knob" not in argv


def test_dense_gfx950_knob_flags_pin_knobs():
    h = _Harness()
    L.dense_main("gfx950", ["--bn", "128", "--waves-per-eu", "1"], run_bench=h)
    _, argv = h.only
    assert _option(argv, "--knob") == ["block_n=128", "waves_per_eu=1"]


def test_dense_gfx950_fp8_is_bf16_with_fp8_kv():
    h = _Harness()
    L.dense_main("gfx950", ["--dtype", "fp8", "--mode", "causal"], run_bench=h)
    doc, _ = h.only
    assert doc["specs"]
    assert all(s["dtype"] == "bf16" and s["fp8"] == {"kv": True} for s in doc["specs"])


def test_dense_gfx942_dry_run_and_csv():
    h = _Harness()
    L.dense_main("gfx942", ["--dry-run", "--output-csv", "/o.csv"], run_bench=h)
    _, argv = h.only
    assert "--list-only" in argv
    assert _option(argv, "--csv") == ["/o.csv"]


def test_dense_gfx942_varlen_runs_nothing():
    h = _Harness()
    assert L.dense_main("gfx942", ["--mode", "varlen"], run_bench=h) == 3
    assert not h.runs


def test_dense_emit_shapes_writes_the_converter_records(tmp_path):
    out = tmp_path / "s.jsonl"
    h = _Harness()
    assert L.dense_main("gfx950", ["--emit-shapes", str(out)], run_bench=h) == 0
    assert not h.runs
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines == C.dense_shape_records("gfx950")


# ---------------------------------------------------------------- gfx1151


def test_sdpa_runs_the_gfx1151_list_checked():
    h = _Harness()
    L.sdpa_main(
        ["--graph-count", "8", "--repeats", "3", "--arch", "gfx1151"], run_bench=h
    )
    doc, argv = h.only
    assert doc["specs"] == _committed("gfx1151_sdpa.json")["specs"]
    assert "--check" in argv
    assert _option(argv, "--iters") == ["8"]
    assert _option(argv, "--batches") == ["3"]
    assert _option(argv, "--arch") == ["gfx1151"]
    assert _option(argv, "--timing") == ["graph"]  # the script timed HIP graphs


# ------------------------------------------------------------ correctness


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_prefill2d_checks_correctness_by_default(arch):
    """The old script compared every variant to the reference: the wrapper
    must not time a wrong kernel."""
    h = _Harness()
    assert L.prefill2d_main(arch, ["--limit", "1"], run_bench=h) == 0
    assert h.runs
    for _, argv in h.runs:
        assert "--check" in argv


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_checks_correctness_by_default(arch):
    """The old dense script was the kernel's numeric gate."""
    h = _Harness()
    assert L.dense_main(arch, [], run_bench=h) == 0
    _, argv = h.only
    assert "--check" in argv


def test_bench_arg_no_check_opts_out_last():
    h = _Harness()
    L.dense_main("gfx950", ["--bench-arg=--no-check"], run_bench=h)
    _, argv = h.only
    assert argv.index("--no-check") > argv.index("--check")
