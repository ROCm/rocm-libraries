# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GateRes Gate loads carry `nt` only when each request reads a full cache line.

NonTemporalGate -1 (the default) resolves per solution from the Gate read width, an explicit value
is kept, and a Gate read narrower than StoreVectorWidth (edge branches) never carries `nt`. Emit
kernels from the sparse Gate test configs and check the `nt` modifier on each emitted Gate load.
"""

from pathlib import Path
import tempfile

import pytest
import yaml

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_SPARSE = Path(__file__).resolve().parents[1] / "common" / "sparse"
_BYTES = {"ubyte_d16": 1, "ubyte_d16_hi": 1, "short_d16": 2, "short_d16_hi": 2, "dword": 4,
          "dwordx2": 8, "dwordx3": 12, "dwordx4": 16, "d16_u8": 1, "d16_hi_u8": 1, "d16_b16": 2,
          "d16_hi_b16": 2, "b32": 4, "b64": 8, "b96": 12, "b128": 16}
_SMALL_MI = [16, 16, 32, 1, 1, 1, 1, 1, 1]


def _gate_loads(config, arch="gfx942", sparse=None, depthU=64, **fork):
    """Emit one kernel and return {(bytes per lane, has nt)} for its Gate loads."""
    cfg = yaml.safe_load((_SPARSE / config).read_text())
    if sparse:
        cfg["BenchmarkProblems"][0][0]["Sparse"] = sparse
    group = cfg["BenchmarkProblems"][0][1]
    params = {k: v for d in group["ForkParameters"] for k, v in d.items()}
    params.update({"GlobalSplitU": [1], "GlobalSplitUAlgorithm": ["MultipleBuffer"]})
    params["MatrixInstruction"] = [fork.pop("mi", params["MatrixInstruction"][-1])]
    if depthU:
        params["DepthU"] = [depthU]
    params.update({k: [v] for k, v in fork.items()})
    group["ForkParameters"] = [{k: v} for k, v in params.items()]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / config.replace("/", "_")
        path.write_text(yaml.safe_dump(cfg))
        kernels = emit_kernels_from_config(str(path), limit=1, arch=arch)
    assert len(kernels) == 1, config
    name, src, err = kernels[0]
    assert err == 0, name
    loads = set()
    for line in src.splitlines():
        if line.startswith("buffer_load_") and "load Gate" in line:
            code = line.split("//", 1)[0].split()
            loads.add((_BYTES[code[0][len("buffer_load_"):]], "nt" in code[1:]))
    assert loads, name
    return loads


def test_full_line_reads_keep_nt_and_edge_reads_drop_it():
    # SourceSwap, 16 lanes x 4 f16 = 128B per request: nt on the full-tile loads only.
    assert _gate_loads("gfx94x/fp16_gate_r.yaml", VectorWidthA=4) == {(8, True), (2, False)}


@pytest.mark.parametrize("config,fork", [
    # SourceSwap off: 4 lanes per MFMA output column read at most 64B.
    ("gfx94x/fp16_gate_r.yaml", dict(sparse=1, SourceSwap=False, mi=_SMALL_MI)),
    # SourceSwap lanes are VectorWidthA apart: 16 lanes x 4 f16 would be 128B, but a store width
    # of 4 under VectorWidthA 8 leaves gaps.
    ("gfx94x/fp16_gate_r.yaml", dict(VectorWidthA=8, StoreVectorWidth=4)),
    # f32 Gate reads full lines but f8 Gate does not; one hint serves both.
    ("gfx94x/f8n_gate_r.yaml", dict(VectorWidthA=4)),
])
def test_partial_reads_drop_nt(config, fork):
    assert not any(nt for _, nt in _gate_loads(config, **fork))


def test_explicit_value_is_kept():
    assert _gate_loads("gfx94x/fp16_gate_r.yaml", VectorWidthA=4, NonTemporalGate=0) == {(8, False), (2, False)}
    loads = _gate_loads("gfx94x/fp16_gate_r.yaml", sparse=1, SourceSwap=False, mi=_SMALL_MI, NonTemporalGate=4)
    assert loads == {(8, True), (2, False)}


def test_temporal_hint_arch_resolves_auto_before_scope_check():
    # gfx1250 has no nt bit; TemporalHintGate=3 rejects a NonTemporalGate with both scope bits set.
    loads = _gate_loads("gfx1250/spmm_gate.yaml", arch="gfx1250", depthU=None, NonTemporalGate=-1, TemporalHintGate=3)
    assert not any(nt for _, nt in loads)
