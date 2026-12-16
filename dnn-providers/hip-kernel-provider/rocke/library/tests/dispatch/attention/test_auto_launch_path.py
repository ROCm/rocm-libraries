# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``auto_launch_path`` names the path ``run_unified_attention_torch`` launches.

``explain`` and the dispatch explainers name the kernel from
``auto_launch_path``; the runner makes the same choice inline on its hot path.
Each launcher is replaced by a spy, so the path the runner actually reaches is
compared with the one ``auto_launch_path`` predicts (CPU only, no kernel
builds).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import kernels.common.attention_unified as au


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
