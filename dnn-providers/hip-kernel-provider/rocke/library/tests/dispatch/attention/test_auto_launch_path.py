# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``auto_launch_path`` names the path ``run_unified_attention_torch`` launches.

``explain`` and the dispatch explainers name the kernel from
``auto_launch_path``; the runner makes the same choice inline on its hot path.
Launcher spies compare the runner's path with the one ``auto_launch_path``
predicts. Name checks build the production KernelDef without lowering,
compiling, or launching it; all tests are CPU-only.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import kernels.common.attention_unified as au
from dispatch.attention import dispatch_attention
from dispatch.attention.common import (
    AttentionMaskType,
    AttentionRequest,
    attention_problem,
)
from dispatch.attention_spec.explain import kernel_name


class _Launched(Exception):
    pass


def _problem(**changes) -> au.UnifiedAttentionProblem:
    fields = dict(
        total_q=2048,
        num_seqs=1,
        num_query_heads=64,
        num_kv_heads=8,
        head_size=128,
        block_size=64,
        max_seqlen_q=2048,
        max_seqlen_k=2048,
        dtype="bf16",
        num_cus=304,
        num_kv_blocks=32,
    )
    fields.update(changes)
    return au.UnifiedAttentionProblem(**fields)


_PROBLEMS = {
    "prefill": {},
    "long_decode": dict(
        total_q=4, num_seqs=4, max_seqlen_q=1, max_seqlen_k=16384, num_kv_blocks=1024
    ),
    "fp8_prefill": dict(use_fp8=True),
    "lse_prefill": dict(emit_lse=True),
    # gfx942: the LSE-off form runs on a builder with no LSE store, and the
    # default tiled spec exceeds the LDS budget, so LSE goes to split-KV.
    "lse_d256_block32": dict(
        head_size=256, block_size=32, emit_lse=True, num_kv_blocks=64
    ),
    "no_tiled_head_size": dict(head_size=72),
    "lse_no_tiled_head_size": dict(head_size=72, emit_lse=True),
}


def _launched(monkeypatch, problem, arch) -> str:
    """The path the runner launches: ``"3d"``, ``"2d"``, ``"scalar"``, or
    ``"refused"`` (``NotImplementedError`` before any launch)."""

    def launch(path):
        def spy(*_args, **_kwargs):
            raise _Launched(path)

        return spy

    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: arch)
    monkeypatch.setattr(au, "validate_unified_lse", lambda *a, **k: None)
    monkeypatch.setattr(au, "_run_3d_tiled", launch("3d"))
    monkeypatch.setattr(au, "_get_2d_launcher", launch("2d"))
    monkeypatch.setattr(au, "_get_scalar_launcher", launch("scalar"))
    try:
        au.run_unified_attention_torch(
            problem=problem,
            q=None,
            k=None,
            v=None,
            out=None,
            cu_seqlens_q=None,
            seqused_k=None,
            softmax_scale=0.1,
            block_table=SimpleNamespace(
                shape=(problem.num_seqs, problem.num_kv_blocks)
            ),
            softcap=0.0,
        )
    except _Launched as launched:
        return str(launched)
    except NotImplementedError:
        return "refused"
    raise AssertionError("the runner returned without reaching a launcher")


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
@pytest.mark.parametrize("name", sorted(_PROBLEMS))
def test_runner_launches_the_auto_launch_path(monkeypatch, arch, name):
    changes = dict(_PROBLEMS[name])
    if changes.get("use_fp8"):
        changes["fp8_fnuz"] = arch == "gfx942"
    problem = _problem(**changes)
    predicted = au.auto_launch_path(problem, arch)
    launched = _launched(monkeypatch, problem, arch)
    if predicted == "scalar":
        # No tiled path: the scalar fallback, unless its own gate (or LSE,
        # which it cannot write) refuses.
        assert launched in ("scalar", "refused"), (arch, name, launched)
        if problem.emit_lse:
            assert launched == "refused"
    else:
        assert launched == predicted, (arch, name)


def test_each_path_is_reached():
    """The table covers split-KV, tiled 2D and the scalar fallback."""
    paths = {
        au.auto_launch_path(
            _problem(
                **{
                    **changes,
                    **({"fp8_fnuz": True} if changes.get("use_fp8") else {}),
                }
            ),
            arch,
        )
        for changes in _PROBLEMS.values()
        for arch in ("gfx942", "gfx950", "gfx1250")
    }
    assert paths == {"3d", "2d", "scalar"}


@pytest.mark.parametrize(
    "head_size,sliding_window,suffix",
    [
        pytest.param(256, 0, "_4wgqa", id="d256-causal"),
        pytest.param(128, 1024, "_4wgqa_fold", id="d128-sliding-window"),
        pytest.param(128, 0, "", id="d128-causal-control"),
    ],
)
def test_explained_kernel_name_matches_production_builder(
    head_size, sliding_window, suffix
):
    request = AttentionRequest(
        batch=1,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=4096,
        seqlen_k=4096,
        hdim_q=head_size,
        hdim_v=head_size,
        dtype="bf16",
        arch="gfx942",
        num_cus=304,
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        sliding_window=sliding_window,
    )
    result = dispatch_attention(request)
    problem = attention_problem(request)
    assert result.spec.path == "2d"
    assert au.auto_launch_path(problem, request.arch) == "2d"
    production = au._tiled_2d_kernel(problem, request.arch)
    base_name = au._tiled_spec_from_problem(problem, request.arch).kernel_name()
    assert production.name == base_name + suffix
    assert kernel_name(result, result.spec.path) == production.name
    assert au.tiled_2d_kernel_name(problem, request.arch) == production.name


def test_kernel_name_uses_the_real_query_token_count(monkeypatch):
    """A ragged / paged request routes on ``sum(seq_lens_q)`` (what the launch
    uses), not ``batch * seqlen_q``: ``kernel_name`` must name the kernel for
    the same problem."""
    import dispatch.attention.common as common

    request = AttentionRequest(
        batch=4,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=4096,
        seqlen_k=4096,
        hdim_q=128,
        hdim_v=128,
        dtype="bf16",
        arch="gfx942",
        num_cus=304,
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
    )
    result = dispatch_attention(request)
    seen = []
    real = common.unified_kernel_name

    def spy(problem, path, arch):
        seen.append(problem.total_q)
        return real(problem, path, arch)

    monkeypatch.setattr(common, "unified_kernel_name", spy)
    kernel_name(result, result.spec.path)
    kernel_name(result, result.spec.path, 4096 + 3)
    assert seen == [4 * 4096, 4096 + 3]
