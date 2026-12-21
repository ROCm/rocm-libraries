# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge & ROCKE_BACKEND=cpp|both tests for gfx950 kda_chunkwise."""

from __future__ import annotations

import os
import threading
from dataclasses import asdict

import pytest
import rocke_library_engine as native
from kernels.gfx950.kda_chunkwise import (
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
from parity.gfx950_kda_chunkwise_emit import _CONFIGS
from rocke.core.backend import resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify

_REQUIRED_SYMBOLS = (
    "gfx950_kda_chunk_prep_lower_llvm",
    "gfx950_kda_chunk_prep_serialize_ir",
    "gfx950_kda_chunk_prep_verify",
    "gfx950_kda_chunk_fused_lower_llvm",
    "gfx950_kda_chunk_fused_serialize_ir",
    "gfx950_kda_chunk_fused_verify",
    "gfx950_kda_chunk_scan_lower_llvm",
    "gfx950_kda_chunk_scan_serialize_ir",
    "gfx950_kda_chunk_scan_verify",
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

_VALID_INDICES = list(range(26)) + list(range(78, 82)) + list(range(100, 108))
_INVALID_INDICES = [i for i in range(len(_CONFIGS)) if i not in _VALID_INDICES]


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if any gfx950 kda_chunkwise binding symbol is absent."""
    missing = [sym for sym in _REQUIRED_SYMBOLS if not hasattr(native, sym)]
    assert not missing, f"rocke_library_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    kind, spec, arch = _CONFIGS[index]
    fields = asdict(spec)

    # Pure Python reference oracle.
    py_kernel = _BUILDERS[kind](spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct rocke_library_engine calls (no fallback possible).
    assert (
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, arch) == py_ir
    )
    assert getattr(native, f"gfx950_kda_chunk_{kind}_lower_llvm")(fields, arch) == py_ll
    assert getattr(native, f"gfx950_kda_chunk_{kind}_verify")(fields, arch) == py_diags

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
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, arch)
    assert str(cpp_exc.value) == str(py_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        _LOWERERS[kind](spec, arch=arch, backend="cpp", want_ir=True)
    assert str(routed_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("min_occupancy", [0, -1])
def test_scan_non_positive_min_occupancy_rejected_identically(min_occupancy):
    spec = KdaChunkScanSpec(min_occupancy=min_occupancy)
    fields = asdict(spec)
    expected = (
        f"invalid kda_chunk_scan spec for gfx950: "
        f"min_occupancy ({min_occupancy}) must be positive"
    )

    with pytest.raises(ValueError) as py_exc:
        build_kda_chunk_scan(spec, arch="gfx950")
    assert str(py_exc.value) == expected

    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_kda_chunk_scan_serialize_ir(fields, "gfx950")
    assert str(cpp_exc.value) == expected

    with pytest.raises(ValueError) as routed_exc:
        lower_kda_chunk_scan(spec, arch="gfx950", backend="cpp", want_ir=True)
    assert str(routed_exc.value) == expected


@pytest.mark.parametrize("bad_flag", [1, 0, None, "false"])
@pytest.mark.parametrize(
    "kind,cls,field_name",
    [
        ("prep", KdaChunkPrepSpec, "raw_inputs"),
        ("prep", KdaChunkPrepSpec, "fuse_gate"),
        ("fused", KdaChunkFusedSpec, "has_initial_state"),
        ("fused", KdaChunkFusedSpec, "overlay_lds"),
        ("scan", KdaChunkScanSpec, "has_initial_state"),
        ("scan", KdaChunkScanSpec, "token_major_io"),
    ],
)
def test_strict_bool_flag_rejection_parity(kind, cls, field_name, bad_flag):
    """Non-bool flags (1, 0, None, 'false') must be rejected identically by Python and C++."""
    with pytest.raises(ValueError) as py_exc:
        cls(**{field_name: bad_flag})

    fields = asdict(cls())
    fields[field_name] = bad_flag
    with pytest.raises(ValueError) as cpp_exc:
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)


def test_binding_strict_type_boundaries_and_unexpected_fields():
    prep_fields = asdict(KdaChunkPrepSpec())
    prep_fields["unknown_knob"] = 1
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx950_kda_chunk_prep_serialize_ir(prep_fields, "gfx950")

    bad_tile = asdict(KdaChunkPrepSpec(tile=KdaTileSpec()))
    bad_tile["tile"]["bogus"] = 42
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx950_kda_chunk_prep_serialize_ir(bad_tile, "gfx950")

    bad_int_bool = asdict(KdaChunkPrepSpec())
    bad_int_bool["head_k"] = True
    with pytest.raises(TypeError, match="head_k must be an int"):
        native.gfx950_kda_chunk_prep_serialize_ir(bad_int_bool, "gfx950")

    bad_float_bool = asdict(KdaChunkPrepSpec())
    bad_float_bool["lower_bound"] = True
    with pytest.raises(TypeError, match="lower_bound must be a float"):
        native.gfx950_kda_chunk_prep_serialize_ir(bad_float_bool, "gfx950")


@pytest.mark.parametrize("bad", [True, "-5.0", None])
def test_lower_bound_type_rejection_parity(bad):
    """A non-number lower_bound is the same TypeError in Python and the bridge."""
    with pytest.raises(TypeError) as py_exc:
        KdaChunkPrepSpec(lower_bound=bad)
    fields = asdict(KdaChunkPrepSpec())
    fields["lower_bound"] = bad
    with pytest.raises(TypeError) as cpp_exc:
        native.gfx950_kda_chunk_prep_serialize_ir(fields, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value) == "lower_bound must be a float"


_SPEC_CLASSES = {
    "prep": KdaChunkPrepSpec,
    "fused": KdaChunkFusedSpec,
    "scan": KdaChunkScanSpec,
}
_INT_MAX = 2**31 - 1
_BEYOND_INT = [2**31, -(2**31) - 1, 2**64, -(2**70)]
_ENTRIES = ("serialize_ir", "lower_llvm", "verify")


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize("value", _BEYOND_INT)
@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
@pytest.mark.parametrize("field_name", ["head_k", "head_v", "tile.chunk"])
def test_native_refuses_ints_beyond_c_int_range(kind, field_name, value, entry):
    """Called directly (no Python-first routing), the bridge refuses an exact int
    its C ``int`` cannot hold with NotImplementedError naming the field, not
    pybind's opaque cast RuntimeError. Python is not made to reject these."""
    fields = asdict(_SPEC_CLASSES[kind]())
    owner, _, leaf = field_name.rpartition(".")
    (fields[owner] if owner else fields)[leaf] = value
    with pytest.raises(NotImplementedError) as exc:
        getattr(native, f"gfx950_kda_chunk_{kind}_{entry}")(fields, "gfx950")
    assert leaf in str(exc.value)
    assert "C int range" in str(exc.value)
    assert str(exc.value).endswith("use the python backend")


@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
def test_native_int_max_is_not_a_range_error(kind):
    """INT_MAX still reaches the spec validator (refused there, as a ValueError)
    while INT_MAX + 1 is the bridge's range refusal."""
    fields = asdict(_SPEC_CLASSES[kind]())
    fields["head_k"] = _INT_MAX
    with pytest.raises(ValueError):
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, "gfx950")
    fields["head_k"] = _INT_MAX + 1
    with pytest.raises(NotImplementedError):
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, "gfx950")


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1])
@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
def test_routed_outcome_for_ints_beyond_c_int_range(kind, value):
    """What the public lowerer raises for head_k beyond the C int range.

    ``python`` and ``both`` build with Python first, and the Python validator
    refuses the value with its ordinary ValueError before any bridge call, so
    ``both`` never reaches the bridge's NotImplementedError (and the two messages
    are the same). Only an explicit ``cpp`` route reaches the bridge."""
    spec = _SPEC_CLASSES[kind](head_k=value)
    messages = {}
    for mode in ("python", "both"):
        with pytest.raises(ValueError) as exc:
            _LOWERERS[kind](spec, arch="gfx950", backend=mode, want_ir=True)
        messages[mode] = str(exc.value)
    assert messages["python"] == messages["both"]
    with pytest.raises(NotImplementedError, match="head_k is outside the C int range"):
        _LOWERERS[kind](spec, arch="gfx950", backend="cpp", want_ir=True)


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_not_python_when_requested(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_kda_chunk_prep(KdaChunkPrepSpec(), arch="gfx950", want_ir=True)
    assert res.backend == mode


@pytest.mark.parametrize(
    "kind,cls,field_name,is_tile",
    [
        ("scan", KdaChunkScanSpec, "value_splits", False),
        ("scan", KdaChunkScanSpec, "min_occupancy", False),
        ("prep", KdaChunkPrepSpec, "head_k", False),
        ("prep", KdaChunkPrepSpec, "chunk", True),
    ],
)
def test_strict_int_field_rejects_bool_across_python_cpp_and_both(
    kind, cls, field_name, is_tile
):
    """Bool values for int fields must be rejected symmetrically by Python, C++, and routed both."""
    with pytest.raises(TypeError, match=f"{field_name} must be an int"):
        if is_tile:
            cls(tile=KdaTileSpec(**{field_name: True}))
        else:
            cls(**{field_name: True})

    fields = asdict(cls())
    if is_tile:
        fields["tile"][field_name] = True
    else:
        fields[field_name] = True
    with pytest.raises(TypeError, match=f"{field_name} must be an int"):
        getattr(native, f"gfx950_kda_chunk_{kind}_serialize_ir")(fields, "gfx950")

    class _IntSub(int):
        pass

    sub_val = _IntSub(16)
    with pytest.raises(TypeError, match=f"{field_name} must be an int"):
        if is_tile:
            cls(tile=KdaTileSpec(**{field_name: sub_val}))
        else:
            cls(**{field_name: sub_val})

    spec = cls(tile=KdaTileSpec())
    if is_tile:
        object.__setattr__(spec.tile, field_name, True)
    else:
        object.__setattr__(spec, field_name, True)
    with pytest.raises(TypeError, match=f"{field_name} must be an int"):
        _LOWERERS[kind](spec, arch="gfx950", backend="cpp", want_ir=True)


def test_concurrent_python_backend_override_does_not_mutate_env(monkeypatch):
    """Concurrent backend='python' calls under ROCKE_BACKEND=cpp must never mutate os.environ."""
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    spec = KdaChunkPrepSpec()

    def _worker() -> None:
        try:
            barrier.wait()
            for _ in range(4):
                assert os.environ["ROCKE_BACKEND"] == "cpp"
                res = lower_kda_chunk_prep(
                    spec, arch="gfx950", backend="python", want_ir=True
                )
                assert res.backend == "python"
                assert os.environ["ROCKE_BACKEND"] == "cpp"
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"concurrent backend override errors: {errors!r}"
    assert os.environ["ROCKE_BACKEND"] == "cpp"


# Text whose repr() CPython decides with its Unicode tables: the refusal text
# carries ``{dtype!r}``, so the native text must escape the same code points.
_NONPRINTABLE_TEXTS = [
    "bf16\u00a0",
    "bf16\u2028",
    "\u00ad",
    "bf16\u200b",
    "\ufeff",
    "\ue000",
    "\U0010ffff",
    "\u0378",
    "e\u0301",
    "\U0001f600",
    "'\u00a0\"",
]


@pytest.mark.parametrize("text", _NONPRINTABLE_TEXTS, ids=ascii)
def test_dtype_refusal_repr_is_cpythons_for_nonprintable_text(text):
    """``unsupported dtype {dtype!r}``: the native text equals Python's, escapes and all."""
    spec = KdaChunkPrepSpec(dtype=text)
    fields = asdict(spec)
    with pytest.raises(ValueError) as py_exc:
        build_kda_chunk_prep(spec, arch="gfx950")
    assert repr(text) in str(py_exc.value)

    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_kda_chunk_prep_serialize_ir(fields, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)
    assert repr(text) in str(cpp_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        lower_kda_chunk_prep(spec, arch="gfx950", backend="cpp", want_ir=True)
    assert str(routed_exc.value) == str(py_exc.value)


def test_kda_prep_lower_bound_names_stay_distinct_beyond_six_digits():
    """lower_bound=-5.0000001 and -5.0000002 must not collide on ':g' in either engine."""
    s1 = KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=-5.0000001)
    s2 = KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=-5.0000002)
    assert s1.kernel_name() != s2.kernel_name()
    for s in (s1, s2):
        py_res = lower_kda_chunk_prep(s, arch="gfx950", backend="python")
        cpp_res = lower_kda_chunk_prep(s, arch="gfx950", backend="cpp")
        assert py_res.llvm_text == cpp_res.llvm_text
    assert (
        lower_kda_chunk_prep(s1, arch="gfx950", backend="cpp").llvm_text
        != lower_kda_chunk_prep(s2, arch="gfx950", backend="cpp").llvm_text
    )


def test_binding_rejects_partial_tile_or_spec_dict():
    fused = asdict(KdaChunkFusedSpec())
    del fused["tile"]["block_size"]
    with pytest.raises(TypeError, match="missing field 'block_size' in KdaTileSpec"):
        native.gfx950_kda_chunk_fused_serialize_ir(fused, "gfx950")
    prep = asdict(KdaChunkPrepSpec())
    del prep["head_k"]
    with pytest.raises(TypeError, match="missing field 'head_k' in KdaChunkPrepSpec"):
        native.gfx950_kda_chunk_prep_serialize_ir(prep, "gfx950")
