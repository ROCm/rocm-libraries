# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric parity for DSA top-k selection (gfx942 / gfx950).

Compiles the kernel, launches it through the numpy ``run_manifest`` path, and
grades the selected indices against ``hostpack.ref_topk_select``.

The gate is an exact index-set match, not a tolerance. Selection emits integer
positions, so a near-miss is a bug rather than rounding, and a selection error
that survived this stage would be absorbed into the attention tolerance
downstream and become very hard to attribute.

The shapes deliberately cover the cases where the selection's edges live rather
than only the happy path: rows the causal bound leaves shorter than k, a key
length that is not a multiple of the block, a tie-heavy score matrix that
exercises the tie budget at the threshold, and both radix digit widths.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

_ARCHES = ("gfx942", "gfx950")

# (Q, Sk, k, block_size, bits_per_pass, q_pos_base, ties, label)
_SHAPES = [
    (4, 256, 32, 256, 8, 1024, False, "basic"),
    # The mixed row: the causal bound falls strictly inside the row, so a real
    # selection (k < n_valid) runs with the poisoned future region present in
    # the same row. Every other case either sees the whole row or is a short
    # row that selects everything, so neither catches a kernel that reads past
    # the bound while still having enough candidates to fill k.
    (8, 1024, 64, 256, 8, 500, False, "bound_inside_the_row"),
    (4, 256, 32, 256, 8, 0, False, "causal_short_rows"),
    (8, 1024, 64, 256, 8, 4096, False, "wider"),
    (4, 300, 32, 256, 8, 4096, False, "ragged_seqlen_k"),
    (4, 256, 32, 256, 8, 1024, True, "ties_at_threshold"),
    (4, 256, 32, 256, 4, 1024, False, "bits_per_pass_4"),
    (4, 256, 32, 64, 4, 1024, False, "single_wave_block"),
    (2, 64, 48, 256, 8, 0, False, "k_near_seqlen_k_causal"),
    # The size the models actually ship: k=2048 over a long context, at the
    # widest block the validator admits. Everything above runs a small k and a
    # 256-lane block, so nothing else exercises the 1024-lane scan or a tie
    # budget and output row of this size.
    (2, 8192, 2048, 1024, 8, 8192, False, "shipping_k2048_b1024"),
]


def _gpu_arch() -> str:
    """Torch-free device probe; empty string when no GPU is reachable."""
    try:
        from rocke.runtime.hip_module import get_device_arch

        return str(get_device_arch(0))
    except Exception:  # pragma: no cover - depends on the host
        return ""


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("Q,Sk,k,block,bits,q_pos_base,ties,label", _SHAPES)
def test_topk_selection_matches_oracle(
    arch, Q, Sk, k, block, bits, q_pos_base, ties, label
):
    if arch not in _gpu_arch():
        pytest.skip(f"needs a {arch} GPU")

    from rocke.helpers.compile import compile_kernel
    from rocke.run_manifest import run_manifest

    from builders.common.dsa.topk_manifest import make_dsa_topk_manifest
    from kernels.common.dsa_topk import (
        TopkSpec,
        TopkTileSpec,
        build_dsa_topk,
        dsa_topk_signature,
    )

    spec = TopkSpec(
        seqlen_q=Q,
        seqlen_k=Sk,
        k=k,
        tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
    )
    artifact = compile_kernel(build_dsa_topk(spec, arch=arch), arch=arch)
    assert artifact.hsaco_bytes > 0

    manifest = make_dsa_topk_manifest(
        artifact=artifact,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=q_pos_base,
        default_shape=(Q, Sk, k),
        ties=ties,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        man_path = tmp / "topk.manifest.json"
        hsaco_path = tmp / f"{spec.kernel_name()}.hsaco"
        man_path.write_text(json.dumps(manifest))
        hsaco_path.write_bytes(artifact.hsaco)
        summary = run_manifest(man_path, hsaco_path, shape=None, verify=True)

    assert summary.bad_count == 0, (
        f"{arch}/{label}: {summary.bad_count}/{summary.total} selected entries "
        f"differ from the oracle"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
