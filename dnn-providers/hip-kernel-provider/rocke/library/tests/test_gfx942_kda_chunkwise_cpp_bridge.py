# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge & ROCKE_BACKEND=cpp|both tests for gfx942 kda_chunkwise."""

from __future__ import annotations

import os
from dataclasses import asdict

import pytest
import rocke_library_engine as native
from kernels.gfx942.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
    build_kda_chunk_fused,
    build_kda_chunk_prep,
    build_kda_chunk_scan,
    lower_kda_chunk_fused,
    lower_kda_chunk_prep,
    lower_kda_chunk_scan,
)
from parity.gfx942_kda_chunkwise_emit import _CONFIGS
from rocke.core.backend import resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify

_REQUIRED_SYMBOLS = (
    "gfx942_kda_chunk_prep_lower_llvm",
    "gfx942_kda_chunk_prep_serialize_ir",
    "gfx942_kda_chunk_prep_verify",
    "gfx942_kda_chunk_fused_lower_llvm",
    "gfx942_kda_chunk_fused_serialize_ir",
    "gfx942_kda_chunk_fused_verify",
    "gfx942_kda_chunk_scan_lower_llvm",
    "gfx942_kda_chunk_scan_serialize_ir",
    "gfx942_kda_chunk_scan_verify",
)

_BUILDERS = {
    "prep": build_kda_chunk_prep,
    "fused": build_kda_chunk_fused,
    "scan": build_kda_chunk_scan,
}

_LOWERERS = {
    "prep": lower_kda_chunk_prep,
    "fused": lower_kda_chunk_fused,
    "scan": lower_kda_chunk_scan,
}

_VALID_INDICES = list(range(16))
_INVALID_INDICES = list(range(16, len(_CONFIGS)))


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if any gfx942 kda_chunkwise binding symbol is absent."""
    missing = [sym for sym in _REQUIRED_SYMBOLS if not hasattr(native, sym)]
    assert not missing, f"rocke_library_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    kind, spec, arch = _CONFIGS[index]
    fields = asdict(spec)

    # Pure Python reference oracle.
    py_kernel = _BUILDERS[kind](spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch)
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct rocke_library_engine calls (no fallback possible).
    assert (
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(fields, arch) == py_ir
    )
    assert getattr(native, f"gfx942_kda_chunk_{kind}_lower_llvm")(fields, arch) == py_ll
    assert getattr(native, f"gfx942_kda_chunk_{kind}_verify")(fields, arch) == py_diags

    # Routed lower_kda_chunk_* respects active ROCKE_BACKEND (cpp or both) without fallback.
    active = resolve_backend(None)
    res = _LOWERERS[kind](spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    # Explicitly exercise both cpp and both routes regardless of outer env.
    for mode in ("cpp", "both"):
        r = _LOWERERS[kind](spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll


@pytest.mark.parametrize("index", _INVALID_INDICES)
def test_invalid_configs_rejected_identically(index):
    kind, spec, arch = _CONFIGS[index]
    fields = asdict(spec)

    with pytest.raises(ValueError) as py_exc:
        _BUILDERS[kind](spec, arch=arch)

    with pytest.raises(ValueError) as cpp_exc:
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(fields, arch)
    assert str(cpp_exc.value) == str(py_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        _LOWERERS[kind](spec, arch=arch, backend="cpp", want_ir=True)
    assert str(routed_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("min_occupancy", [0, -1])
def test_scan_non_positive_min_occupancy_rejected_identically(min_occupancy):
    spec = KdaChunkScanSpec(min_occupancy=min_occupancy)
    fields = asdict(spec)
    expected = (
        f"invalid kda_chunk_scan spec for gfx942: "
        f"min_occupancy ({min_occupancy}) must be positive"
    )

    with pytest.raises(ValueError) as py_exc:
        build_kda_chunk_scan(spec, arch="gfx942")
    assert str(py_exc.value) == expected

    with pytest.raises(ValueError) as cpp_exc:
        native.gfx942_kda_chunk_scan_serialize_ir(fields, "gfx942")
    assert str(cpp_exc.value) == expected

    with pytest.raises(ValueError) as routed_exc:
        lower_kda_chunk_scan(spec, arch="gfx942", backend="cpp", want_ir=True)
    assert str(routed_exc.value) == expected


def test_truthy_flag_parity_fused_and_scan():
    """Ordinary Python truthiness (e.g. has_initial_state=1) must match Python identically."""
    fused_int = KdaChunkFusedSpec(
        has_initial_state=1,  # type: ignore[arg-type]
        store_final_state=0,  # type: ignore[arg-type]
        prefetch_inputs=0,  # type: ignore[arg-type]
        overlay_lds=0,  # type: ignore[arg-type]
    )
    fused_bool = KdaChunkFusedSpec(
        has_initial_state=True,
        store_final_state=False,
        prefetch_inputs=False,
        overlay_lds=False,
    )
    py_fused = build_kda_chunk_fused(fused_int, arch="gfx942")
    py_fused_ir = serialize(py_fused)
    py_fused_ll = lower_kernel_to_llvm(py_fused, arch="gfx942")

    # Pass raw int flags directly through the dict AND via lower_kda_chunk_fused.
    fused_dict = asdict(fused_int)
    assert (
        fused_dict["has_initial_state"] == 1
        and type(fused_dict["has_initial_state"]) is int
    )
    assert (
        native.gfx942_kda_chunk_fused_serialize_ir(fused_dict, "gfx942") == py_fused_ir
    )
    assert native.gfx942_kda_chunk_fused_lower_llvm(fused_dict, "gfx942") == py_fused_ll
    for mode in ("cpp", "both"):
        res = lower_kda_chunk_fused(
            fused_int, arch="gfx942", backend=mode, want_ir=True
        )
        assert res.backend == mode
        assert res.ir_text == py_fused_ir
        assert res.llvm_text == py_fused_ll
    assert (
        lower_kda_chunk_fused(
            fused_bool, arch="gfx942", backend="cpp", want_ir=True
        ).llvm_text
        == py_fused_ll
    )

    scan_int = KdaChunkScanSpec(
        has_initial_state=1,  # type: ignore[arg-type]
        store_final_state=0,  # type: ignore[arg-type]
    )
    scan_bool = KdaChunkScanSpec(
        has_initial_state=True,
        store_final_state=False,
    )
    py_scan = build_kda_chunk_scan(scan_int, arch="gfx942")
    py_scan_ir = serialize(py_scan)
    py_scan_ll = lower_kernel_to_llvm(py_scan, arch="gfx942")

    scan_dict = asdict(scan_int)
    assert (
        scan_dict["has_initial_state"] == 1
        and type(scan_dict["has_initial_state"]) is int
    )
    assert native.gfx942_kda_chunk_scan_serialize_ir(scan_dict, "gfx942") == py_scan_ir
    assert native.gfx942_kda_chunk_scan_lower_llvm(scan_dict, "gfx942") == py_scan_ll
    for mode in ("cpp", "both"):
        res = lower_kda_chunk_scan(scan_int, arch="gfx942", backend=mode, want_ir=True)
        assert res.backend == mode
        assert res.ir_text == py_scan_ir
        assert res.llvm_text == py_scan_ll
    assert (
        lower_kda_chunk_scan(
            scan_bool, arch="gfx942", backend="cpp", want_ir=True
        ).llvm_text
        == py_scan_ll
    )


def test_binding_rejects_unexpected_fields():
    prep_fields = asdict(KdaChunkPrepSpec())
    prep_fields["unknown_knob"] = 1
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx942_kda_chunk_prep_serialize_ir(prep_fields, "gfx942")

    bad_tile = asdict(KdaChunkPrepSpec(tile=KdaTileSpec()))
    bad_tile["tile"]["bogus"] = 42
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx942_kda_chunk_prep_serialize_ir(bad_tile, "gfx942")


def test_active_env_backend_not_python_when_requested():
    env_backend = os.environ.get("ROCKE_BACKEND")
    if env_backend in ("cpp", "both"):
        res = lower_kda_chunk_prep(KdaChunkPrepSpec(), arch="gfx942", want_ir=True)
        assert res.backend == env_backend
