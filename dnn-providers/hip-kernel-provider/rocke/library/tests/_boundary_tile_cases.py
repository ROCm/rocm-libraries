# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The cases of the tiled 2D ``use_boundary_tile_mask`` numeric test, per arch.

Shared by the on-GPU test (``test_tiled_2d_boundary_tile_numeric.py``) and the CPU
test that every case reaches a body the knob admits
(``test_tiled_2d_boundary_tile_emit.py``), so a case that silently resolves to a
body the knob refuses, or to a 4-wave route that ignores it, cannot leave the GPU
test checking nothing.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, replace

import kernels.common.attention_unified as au
import numpy as np
from builders.gfx950.attention.prefill.unified_attention_cases import (
    Scenario,
    band_scenarios,
    nomask_scenarios,
    topleft_scenarios,
)

from ._attention_paged_cases import case_problem

SPLIT_FIELD = {
    "gfx950": "use_mask_phase_split",
    "gfx942": "use_causal_mask_phase_split",
}


@dataclass(frozen=True)
class BoundaryCase:
    """One scenario of the numeric test.

    ``hipcc``: the production compile route of the case is hipcc, which the test
    takes (it skips where no HIP compiler is installed). ``bitwise``: the knob-on
    output equals the knob-off output bit for bit; false where the knob-off arm
    is the mask phase split, a different loop structure with the same arithmetic.
    """

    scenario: Scenario
    hipcc: bool = False
    bitwise: bool = True

    @property
    def name(self) -> str:
        return self.scenario.name


def scenario(name, *, hq=32, hkv=8, d=128, bs=16, dtype="bf16", seq_lens, **kw):
    pages = sum(-(-kv // bs) for _, kv in seq_lens)
    return Scenario(
        name=name,
        seq_lens=seq_lens,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        dtype=dtype,
        num_blocks=pages + 8,
        **kw,
    )


def scenario_problem(case: Scenario) -> au.UnifiedAttentionProblem:
    """The problem the numeric test launches ``case`` with, without its inputs."""
    inputs = types.SimpleNamespace(
        query=np.empty((sum(q for q, _ in case.seq_lens), 0)),
        sinks=object() if case.use_sinks else None,
        alibi_slopes=object() if case.use_alibi else None,
        qq_bias=object() if case.use_qq_bias else None,
    )
    return case_problem(case, inputs)


def knob_overrides(arch: str) -> dict:
    """The spec overrides of the knob-on arm: the knob, and the mask phase split off
    (the knob replaces it, and the spec refuses both)."""
    return {"use_boundary_tile_mask": True, SPLIT_FIELD[arch]: False}


def refusal(case: Scenario, arch: str) -> str | None:
    """Why the knob-on factory spec of ``case`` on ``arch`` is not a body the knob
    covers (the spec refuses it, or a 4-wave builder serves the route), or None."""
    problem = scenario_problem(case)
    if arch == "gfx942" and au._gfx942_4warp_fast(problem, arch):
        return "served by a gfx942 4-wave GQA builder"
    try:
        au._tiled_spec_from_problem(problem, arch, overrides=knob_overrides(arch))
    except ValueError as err:
        return str(err)
    return None


def _prefill_cases(dtype: str) -> list[Scenario]:
    """Cases both arches run: causal, sliding window (clipped at the start, interior,
    clipped at the end), sinks, bottom-right diagonal, ragged batches, GQA and MHA."""
    s = lambda name, **kw: scenario(f"{name}-{dtype}", dtype=dtype, **kw)  # noqa: E731
    return [
        s("d64-causal-gqa", hq=64, d=64, bs=32, seq_lens=[(2048, 2048)]),
        s("d128-causal-gqa", seq_lens=[(1024, 1024)]),
        s("d128-causal-mha", hq=40, hkv=40, seq_lens=[(2048, 2048)]),
        s(
            "d128-ragged",
            seq_lens=[(37, 37), (300, 812), (1, 900), (1024, 1024)],
        ),
        s("d128-bottom-right", seq_lens=[(512, 4096)]),
        # Rows with no visible key (bottom-right causal, q_len > kv_len).
        s("d128-keyless-rows", seq_lens=[(5, 3), (64, 64)]),
        s(
            "d64-window-wide",
            hq=64,
            d=64,
            bs=32,
            seq_lens=[(4096, 4096)],
            sliding_window=1024,
        ),
        s(
            "d64-window-narrow-sinks",
            hq=64,
            d=64,
            seq_lens=[(2048, 2048)],
            sliding_window=128,
            use_sinks=True,
        ),
        s(
            "d256-window",
            hq=16,
            hkv=2,
            d=256,
            seq_lens=[(2048, 2048)],
            sliding_window=512,
        ),
        s("d128-softcap", seq_lens=[(1024, 1024)], softcap=30.0),
    ]


# The compute-unit count the production cases are launched with: the part the knob's
# default was measured on (the parity harness's own count would route some cells to a
# different body).
PRODUCTION_NUM_CUS = 304


def production_cases() -> list[BoundaryCase]:
    """One case per cell of the gfx942 default-on table, for the test that launches the
    factory spec as it stands (no override) and expects the knob on."""

    def cell(name, dtype, hq, hkv, d, bs, seq_lens=((1024, 1024),), **kw):
        return BoundaryCase(
            scenario(
                f"{name}-{dtype}",
                hq=hq,
                hkv=hkv,
                d=d,
                bs=bs,
                dtype=dtype,
                seq_lens=list(seq_lens),
                **kw,
            )
        )

    out = []
    for dtype in ("bf16", "fp16"):
        out += [
            cell("d64-ring-bs16-g8", dtype, 32, 4, 64, 16),
            cell("d64-ring-bs32-g8", dtype, 64, 8, 64, 32),
        ]
    win = [(2048, 2048)]  # longer than every window, so each is clipped at the start
    out += [
        cell("d64-ring-bs32-ragged", "fp16", 64, 8, 64, 32, [(1024, 1024)] * 3),
        cell("d128-ring-bs16-g4", "fp16", 32, 8, 128, 16, [(1024, 1024)] * 3),
        cell("d128-ring-bs16-g1", "fp16", 40, 40, 128, 16),
        cell("d256-window-g8-wide", "fp16", 16, 2, 256, 16, win, sliding_window=1024),
        cell("d256-window-g8-narrow", "fp16", 16, 2, 256, 16, win, sliding_window=128),
        cell("d256-window-g1-wide", "fp16", 16, 16, 256, 16, win, sliding_window=512),
        cell("d256-window-g1-narrow", "fp16", 16, 16, 256, 16, win, sliding_window=256),
    ]
    return out


def production_problem(case: Scenario, inputs) -> au.UnifiedAttentionProblem:
    """The problem a production case is launched with."""
    return replace(case_problem(case, inputs), num_cus=PRODUCTION_NUM_CUS)


def cases(arch: str) -> list[BoundaryCase]:
    """The numeric cases of ``arch`` in both dtypes."""
    out = [BoundaryCase(c) for dtype in ("bf16", "fp16") for c in _prefill_cases(dtype)]
    if arch == "gfx950":
        for dtype in ("bf16", "fp16"):
            s = lambda name, **kw: scenario(  # noqa: E731
                f"{name}-{dtype}", dtype=dtype, **kw
            )
            out += [
                BoundaryCase(
                    s(
                        "d256-causal",
                        hq=16,
                        hkv=2,
                        d=256,
                        seq_lens=[(2048, 2048)],
                    ),
                    # bf16 D256 compiles through hipcc in production, and its default
                    # arm is the mask phase split.
                    hipcc=dtype == "bf16",
                    bitwise=dtype != "bf16",
                ),
                BoundaryCase(
                    s(
                        "d128-window-beyond-q",
                        seq_lens=[(2048, 2048)],
                        sliding_window=4096,
                    )
                ),
                BoundaryCase(
                    s(
                        "d128-bottom-right-window",
                        seq_lens=[(512, 4096)],
                        sliding_window=1024,
                    )
                ),
            ]
        out += [
            BoundaryCase(c)
            for c in (*topleft_scenarios(), *nomask_scenarios(), *band_scenarios())
            if not (c.use_alibi or c.use_qq_bias)
        ]
    else:
        out += [
            BoundaryCase(
                scenario(
                    "d256-causal-fp16",
                    hq=16,
                    hkv=2,
                    d=256,
                    dtype="fp16",
                    seq_lens=[(2048, 2048)],
                )
            ),
        ]
        for dtype in ("bf16", "fp16"):
            out += [
                BoundaryCase(
                    scenario(
                        f"d128-window-sinks-{dtype}",
                        dtype=dtype,
                        seq_lens=[(2048, 2048)],
                        sliding_window=4096,
                        use_sinks=True,
                    )
                ),
                BoundaryCase(
                    scenario(
                        f"d128-bottom-right-window-sinks-{dtype}",
                        dtype=dtype,
                        seq_lens=[(512, 4096)],
                        sliding_window=1024,
                        use_sinks=True,
                    )
                ),
            ]
    return out
