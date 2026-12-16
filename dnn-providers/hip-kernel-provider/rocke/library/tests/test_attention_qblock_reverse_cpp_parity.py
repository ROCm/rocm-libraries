# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ engine agrees with Python on the longest-first q-block order.

The production selectors turn ``use_qblock_reverse`` on for the causal prefill
cohorts documented on ``_enable_qblock_reverse``. This checks, for a problem in
each cohort and on each side of its bounds, that

* the native selector and the native assembled spec resolve the knob like Python;
* the spec Python selects lowers to byte-identical LLVM in both engines on every
  route that carries the knob (gfx942 main builder, gfx942 GQA D256 lean body,
  gfx950 main builder), and the knob-on kernel differs from the knob-off one in
  both engines.

The cases need the pybind engine and skip without it.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import kernels.common.attention_unified as au
import pytest
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until


@pytest.fixture(scope="module")
def engine():
    return import_or_skip_until("rocke_engine", BUILD_VARIANT)


def _problem(hq, hk, seq, *, num_seqs=1, head_size=128, block_size=16, **kw):
    return UnifiedAttentionProblem(
        total_q=seq * num_seqs,
        num_seqs=num_seqs,
        num_query_heads=hq,
        num_kv_heads=hk,
        head_size=head_size,
        block_size=block_size,
        max_seqlen_q=seq,
        max_seqlen_k=kw.pop("max_seqlen_k", seq),
        dtype=kw.pop("dtype", "bf16"),
        **kw,
    )


# (id, arch, problem, resolved order). Each off row sits one clause away from an on row.
_CASES = [
    ("gfx942-bf16-gqa", "gfx942", _problem(32, 8, 4096), True),
    ("gfx942-bf16-gqa-small-grid", "gfx942", _problem(32, 8, 1024), False),
    ("gfx942-bf16-mha", "gfx942", _problem(32, 32, 4096), True),
    ("gfx942-bf16-batched", "gfx942", _problem(32, 8, 4096, num_seqs=2), True),
    ("gfx942-fp16-gqa", "gfx942", _problem(32, 8, 4096, dtype="fp16"), True),
    (
        "gfx942-chunked-prefill",
        "gfx942",
        _problem(32, 8, 4096, max_seqlen_k=8192),
        False,
    ),
    ("gfx942-window", "gfx942", _problem(32, 8, 4096, sliding_window=4096), False),
    ("gfx942-sinks", "gfx942", _problem(32, 8, 4096, use_sinks=True), False),
    ("gfx942-d256-lean", "gfx942", _problem(16, 2, 8192, head_size=256), True),
    ("gfx942-d256-small-grid", "gfx942", _problem(16, 2, 4096, head_size=256), False),
    ("gfx942-d192", "gfx942", _problem(16, 2, 8192, head_size=192), False),
    ("gfx950-bf16-gqa", "gfx950", _problem(32, 8, 4096), True),
    ("gfx950-bf16-just-over-one-wave", "gfx950", _problem(32, 8, 2048), True),
    ("gfx950-bf16-small-grid", "gfx950", _problem(32, 8, 1024), False),
    ("gfx950-fp16-gqa", "gfx950", _problem(32, 8, 4096, dtype="fp16"), True),
    (
        "gfx950-chunked-prefill",
        "gfx950",
        _problem(32, 8, 4096, max_seqlen_k=8192),
        False,
    ),
    ("gfx950-window", "gfx950", _problem(32, 8, 4096, sliding_window=4096), False),
]
_ON_CASES = [c for c in _CASES if c[3]]


def _ids(cases):
    return [c[0] for c in cases]


def test_cases_cover_both_outcomes_on_both_arches():
    for arch in ("gfx942", "gfx950"):
        outcomes = {c[3] for c in _CASES if c[1] == arch}
        assert outcomes == {True, False}, arch


@pytest.mark.parametrize("case", _CASES, ids=_ids(_CASES))
def test_selection_matches_python(engine, case):
    _, arch, p, expected = case
    assert au._enable_qblock_reverse(p, arch) is expected
    sel = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
    assert sel["enable_qblock_reverse"] is expected
    py_spec = au._tiled_spec_from_problem(p, arch)
    assert py_spec.use_qblock_reverse is expected
    if arch == "gfx942" and au._gfx942_4warp_fast(p, arch):
        return  # the GQA 4-wave cohort takes the discriminator spec
    cpp = getattr(engine, f"{arch}_attn_tiled_spec_from_problem")(asdict(p), arch)
    assert cpp["use_qblock_reverse"] is expected


def _lower_python(kernel, arch):
    from rocke.helpers.compile import _lower_llvm_via_backend

    return _lower_llvm_via_backend(kernel, arch=arch, backend="python", spec=None)


def _lower_both(engine, spec, arch, problem):
    """(python .ll, native .ll) of the production kernel for ``spec``."""
    if arch == "gfx942" and au._gfx942_4warp_fast(problem, arch):
        from kernels.gfx942.attention_tiled_2d import build_gfx942_4warp_gqa

        py = _lower_python(build_gfx942_4warp_gqa(spec, arch=arch), arch)
        return py, engine.gfx942_attention_4warp_gqa_lower_llvm(asdict(spec), arch)
    if arch == "gfx942":
        from kernels.gfx942.attention_tiled_2d import build_unified_attention_2d_tiled

        py = _lower_python(build_unified_attention_2d_tiled(spec, arch=arch), arch)
        return py, engine.gfx942_attention_tiled_2d_lower_llvm(asdict(spec), arch)
    from kernels.gfx950.attention_tiled_2d import build_unified_attention_2d_tiled

    py = _lower_python(build_unified_attention_2d_tiled(spec, arch=arch), arch)
    return py, engine.gfx950_attention_tiled_2d_lower_llvm(asdict(spec), arch)


@pytest.mark.parametrize("case", _ON_CASES, ids=_ids(_ON_CASES))
def test_selected_kernel_lowers_identically(engine, case):
    _, arch, p, _ = case
    on = au._tiled_spec_from_problem(p, arch)
    off = replace(on, use_qblock_reverse=False)
    py_on, cpp_on = _lower_both(engine, on, arch, p)
    py_off, cpp_off = _lower_both(engine, off, arch, p)
    assert cpp_on == py_on
    assert cpp_off == py_off
    # The order is a distinct kernel in both engines (a knob that changed nothing
    # would also be identical across them).
    assert py_on != py_off
    assert cpp_on != cpp_off
