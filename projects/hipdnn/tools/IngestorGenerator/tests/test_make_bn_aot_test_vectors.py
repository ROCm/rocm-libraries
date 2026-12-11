# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_bn_aot_test_vectors.py (no compile, no GPU)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import enumerate_bn_aot_instances as enumerate_tool  # noqa: E402
import launch_surface  # noqa: E402
import make_bn_aot_config as _cfg  # noqa: E402
import make_bn_aot_test_vectors as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
_PACKS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/tests/engines/kernel_ingestor_engine/packs"
)
_HEADERS = {
    "infer": "Gfx950BatchnormInferTestVectors.hpp",
    "fwd_train": "Gfx950BatchnormFwdTrainTestVectors.hpp",
    "bwd": "Gfx950BatchnormBwdTestVectors.hpp",
}


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
    before = list(sys.path)
    old = os.environ.get("ROCKE_LLVM_FLAVOR")
    _cfg._bind_rocke(_ROCKE)
    os.environ["ROCKE_LLVM_FLAVOR"] = "llvm22"
    yield
    sys.path[:] = before
    if old is None:
        os.environ.pop("ROCKE_LLVM_FLAVOR", None)
    else:
        os.environ["ROCKE_LLVM_FLAVOR"] = old


@pytest.fixture(scope="module", params=_cfg.OPS)
def op(request):
    return request.param


@pytest.fixture(scope="module")
def specs(op):
    out = []
    for dtype in _cfg.DTYPES:
        path = _CONFIGS / enumerate_tool.INSTANCE_LIST.format(
            arch="gfx950", op=op, dtype=dtype
        )
        for record in _cfg.read_instance_file(path)["instances"]:
            spec, reason = _cfg.instance_spec("gfx950", op, record)
            assert spec is not None, reason
            out.append(spec)
    return sorted(out, key=lambda s: (_cfg.DTYPES.index(s.dtype), s.label))


@pytest.fixture(scope="module")
def problems(op):
    return tool.synthetic_problems(op)


@pytest.fixture(scope="module")
def rendered(specs, problems):
    return tool.render(specs, problems)


def test_the_namespace_is_per_engine(op):
    assert tool.namespace("gfx950", op) == f"gfx950_batchnorm_{op}_test_vectors"
    with pytest.raises(ValueError):
        tool.namespace("gfx1250", op)
    with pytest.raises(ValueError):
        tool.namespace("gfx950", "train")


def test_the_problem_set_is_fixed(op, problems):
    assert problems == tool.synthetic_problems(op)
    assert {p.op for p in problems} == {op}
    assert {p.layout for p in problems} == {"NCHW", "NHWC"}
    assert {p.dtype for p in problems} == {"fp16", "bf16", "fp32"}
    assert {p.out_dtype for p in problems} == {"same", "fp32"}


def test_every_node_form_is_in_the_problem_set(op, problems):
    forms = {
        "infer": lambda p: p.stat_form,
        "fwd_train": lambda p: (p.running, p.saved),
        "bwd": lambda p: p.saved,
    }[op]
    got = {forms(p) for p in problems}
    expected = {
        "infer": {"var_eps", "inv_var"},
        "fwd_train": {(True, True), (False, True), (False, False)},
        "bwd": {True, False},
    }[op]
    assert got == expected


def test_refusals_are_refused_and_the_rest_is_served(op, specs, problems):
    from builders.common import batchnorm as adapter

    refused = served_rows = 0
    for problem in problems:
        reason = adapter.problem_refusal(problem, "gfx950")
        candidates = adapter.batchnorm_aot_runtime_candidates(
            problem,
            [s for s in specs],
            max_resident=tool.RO_CAPACITY,
        )
        if reason:
            refused += 1
            assert not candidates, problem
        else:
            served_rows += 1
            assert candidates, problem
    expected = len(tool.refusal_problems(op)) + (
        len(tool.edge_problems(op)) if op == "fwd_train" else 0
    )
    assert refused == expected
    assert served_rows >= len(tool.corpus_problems(op))


def test_the_rendering_is_deterministic(specs, problems, rendered):
    assert tool.render(specs, problems) == rendered
    assert "make_bn_aot_test_vectors.py" in rendered


def test_the_rendering_states_every_instance_and_problem(op, specs, problems, rendered):
    assert rendered.count('        {"fp16", "') + rendered.count(
        '        {"bf16", "'
    ) + rendered.count('        {"fp32", "') >= len(specs)
    for spec in specs:
        assert f'"{spec.label}"' in rendered
        assert f"instance_id={spec.instance_id}" in rendered
    assert (
        f"namespace hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_{op}_test_vectors"
        in rendered
    )
    assert "i32 addressing would wrap" in rendered
    assert f"RO_CAPACITY = {tool.RO_CAPACITY};" in rendered


_SERVED_ROW = re.compile(
    r'^        \{\{([-0-9, ]+)\}, "((?:[^"\\]|\\.)*)", "([01]*)", (\d+)ULL, (\d+)ULL, (-?\d+)\},$',
    re.M,
)
_FULL_ROW = re.compile(r"^        \{(\d+), (\d+), \{([^}]*)\}\},$", re.M)


def _fnv1a64(words) -> int:
    """FNV-1a 64 over 64-bit words, each as 8 little-endian bytes, written out here so the
    test does not reuse the tool's fold."""
    h = 0xCBF29CE484222325
    for word in words:
        for shift in range(0, 64, 8):
            h = ((h ^ ((word >> shift) & 0xFF)) * 0x100000001B3) % (1 << 64)
    return h


def _served_rows(rendered):
    block = rendered[rendered.index("servedMatrix()") : rendered.index("fullPlans()")]
    return _SERVED_ROW.findall(block)


def _full_rows(rendered):
    return _FULL_ROW.findall(rendered[rendered.index("fullPlans()") :])


def _int64_word(text: str) -> int:
    return -(1 << 63) if text == "INT64_MIN" else int(text.removesuffix("LL"))


def test_served_digests_match_the_plans(op, specs, problems, rendered):
    from builders.common import batchnorm as adapter

    rows = _served_rows(rendered)
    assert len(rows) == len(problems)
    by_dtype = {d: [s for s in specs if s.dtype == d] for d in _cfg.DTYPES}
    checked = list(range(60)) + list(
        range(len(problems) - len(tool.refusal_problems(op)), len(problems))
    )
    for index in checked:
        problem = problems[index]
        values, reason, served, digest, _, _ = rows[index]
        assert [int(v) for v in values.split(", ")] == tool._problem_values(problem)
        assert reason.replace('\\"', '"').replace("\\\\", "\\") == (
            adapter.problem_refusal(problem, "gfx950")
        )
        plans = [
            adapter.batchnorm_aot_plan(spec, problem, max_resident=tool.RO_CAPACITY)[0]
            for spec in by_dtype[problem.dtype]
        ]
        assert served == "".join("0" if plan is None else "1" for plan in plans)
        assert int(digest) == _fnv1a64(
            plan.digest() for plan in plans if plan is not None
        )


def _plan_kind(spec, plan) -> tuple:
    """What makes a plan's shape differ: family, mode, role, statistics pre-pass,
    zero-fills, launch count and a non-best launch geometry."""
    return (
        spec.kernel_family,
        spec.mode,
        spec.role,
        plan.stats_launches > 0,
        bool(plan.memsets),
        plan.launches,
        spec.geom_rank > 0,
    )


def test_full_plans_cover_the_kinds(op, specs, problems, rendered):
    from builders.common import batchnorm as adapter

    by_dtype = {d: [s for s in specs if s.dtype == d] for d in _cfg.DTYPES}
    expected_kinds = set()
    for problem in problems:
        for spec in by_dtype[problem.dtype]:
            plan, _ = adapter.batchnorm_aot_plan(
                spec, problem, max_resident=tool.RO_CAPACITY
            )
            if plan is not None:
                expected_kinds.add(_plan_kind(spec, plan))
    rows = _full_rows(rendered)
    kinds = []
    for row, instance, serialized in rows:
        problem = problems[int(row)]
        spec = by_dtype[problem.dtype][int(instance)]
        plan, _ = adapter.batchnorm_aot_plan(
            spec, problem, max_resident=tool.RO_CAPACITY
        )
        assert plan is not None
        expected = [
            v - (1 << 64) if v >= 1 << 63 else v
            for v in (x & 0xFFFFFFFFFFFFFFFF for x in plan.serialize())
        ]
        assert [_int64_word(v) for v in serialized.split(", ")] == expected
        kinds.append(_plan_kind(spec, plan))
    assert sorted(kinds, key=repr) == sorted(expected_kinds, key=repr)


def test_helper_and_arg_order_tables(op, specs, rendered):
    from builders.common import batchnorm as adapter

    primaries = [s for s in specs if not s.helper and adapter.helper_specs(s)]
    helper_block = rendered[
        rendered.index("helperRows()") : rendered.index("argOrderRows()")
    ]
    assert helper_block.count('        {"') == len(primaries)
    for kind, names in adapter.ARG_ORDER.items():
        assert (
            f'{{"{kind[0]}", "{kind[1]}", "{kind[2]}", "{";".join(names)}"}}'
            in rendered
        )


def test_the_committed_header_is_what_the_tool_writes(op, specs, rendered):
    path = _PACKS / _HEADERS[op]
    assert path.read_text(encoding="utf-8") == rendered


# The build's ctest puts the compiler that builds the tree (clang++ on the lanes) on PATH.
_HOST_CXX = shutil.which("g++") or shutil.which("clang++")


@pytest.mark.skipif(
    _HOST_CXX is None, reason="no host C++ compiler (g++/clang++) on PATH"
)
def test_the_header_is_valid_cpp(op, rendered, tmp_path):
    header = tmp_path / "vectors.hpp"
    header.write_text(rendered, encoding="utf-8")
    source = tmp_path / "t.cpp"
    source.write_text(
        '#include "vectors.hpp"\n'
        f"int main() {{ namespace v = hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_{op}_test_vectors;"
        " return v::servedMatrix().empty() || v::catalogInstances().empty() ? 1 : 0; }\n"
    )
    result = subprocess.run(
        [_HOST_CXX, "-std=c++17", "-fsyntax-only", f"-I{tmp_path}", str(source)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_main_writes_the_header(op, tmp_path, capsys):
    out = tmp_path / "v.hpp"
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            op,
            "--instances",
            *[
                str(
                    _CONFIGS
                    / enumerate_tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=d)
                )
                for d in _cfg.DTYPES
            ],
            "--output",
            str(out),
        ]
    )
    assert rc == 0 and out.read_text(encoding="utf-8").startswith("// Copyright")
    assert "problems written" in capsys.readouterr().out


def test_main_refuses_a_foreign_list(tmp_path, capsys):
    other = _CONFIGS / enumerate_tool.INSTANCE_LIST.format(
        arch="gfx950", op="bwd", dtype="fp16"
    )
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            "infer",
            "--instances",
            str(other),
            "--output",
            str(tmp_path / "x.hpp"),
        ]
    )
    assert rc == 1 and "is not a gfx950 infer list" in capsys.readouterr().err
