# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge & ROCKE_BACKEND=cpp|both tests for gfx942 kda_chunkwise."""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, replace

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

_VALID_INDICES = list(range(18)) + list(range(72, 79))
_INVALID_INDICES = [i for i in range(len(_CONFIGS)) if i not in _VALID_INDICES]


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if any gfx942 kda_chunkwise binding symbol is absent."""
    missing = [sym for sym in _REQUIRED_SYMBOLS if not hasattr(native, sym)]
    assert not missing, f"rocke_library_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    kind, spec, arch = _CONFIGS[index]
    fields = asdict(spec)

    # Pure Python parity reference.
    py_kernel = _BUILDERS[kind](spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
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


def test_valid_configs_produce_distinct_artifacts():
    """Every valid parity config must emit distinct serialized IR and LLVM IR."""
    ir_hashes = {}
    ll_hashes = {}
    for index in _VALID_INDICES:
        kind, spec, arch = _CONFIGS[index]
        res = _LOWERERS[kind](spec, arch=arch, backend="cpp", want_ir=True)
        ir_h = hashlib.sha256(res.ir_text.encode()).hexdigest()
        ll_h = hashlib.sha256(res.llvm_text.encode()).hexdigest()
        assert (
            ir_h not in ir_hashes
        ), f"config {index} duplicates serialized IR of config {ir_hashes[ir_h]}"
        assert (
            ll_h not in ll_hashes
        ), f"config {index} duplicates LLVM IR of config {ll_hashes[ll_h]}"
        ir_hashes[ir_h] = index
        ll_hashes[ll_h] = index


def test_explicit_python_backend_overrides_env(monkeypatch):
    """Explicit backend='python' must force Python lowering even under ROCKE_BACKEND=cpp."""
    import rocke.core.backend as backend_mod

    monkeypatch.setenv("ROCKE_BACKEND", "cpp")

    def _forbid_cpp(*_args, **_kwargs):
        raise AssertionError("C++ engine must not run when backend='python'")

    monkeypatch.setattr(backend_mod, "_lower_via_cpp_engine", _forbid_cpp)

    for kind, spec in (
        ("prep", KdaChunkPrepSpec()),
        ("fused", KdaChunkFusedSpec()),
        ("scan", KdaChunkScanSpec()),
    ):
        res = _LOWERERS[kind](spec, arch="gfx942", backend="python", want_ir=True)
        assert res.backend == "python"
        assert res.ir_text
        assert res.llvm_text
        assert os.environ["ROCKE_BACKEND"] == "cpp"


def test_explicit_python_backend_does_not_mutate_env_concurrently(monkeypatch):
    """Concurrent backend='python' lowering must not mutate process-wide ROCKE_BACKEND."""
    import threading
    import rocke.core.backend as backend_mod

    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    orig_resolve = backend_mod.resolve_backend
    barrier = threading.Barrier(2)
    observed_env = []

    def _spy_resolve(backend=None):
        observed_env.append(os.environ.get("ROCKE_BACKEND"))
        if backend == "python":
            barrier.wait(timeout=5.0)
        return orig_resolve(backend)

    monkeypatch.setattr(backend_mod, "resolve_backend", _spy_resolve)

    errors = []

    def _worker():
        try:
            res = lower_kda_chunk_prep(
                KdaChunkPrepSpec(), arch="gfx942", backend="python"
            )
            assert res.backend == "python"
            assert res.llvm_text
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert not errors, errors
    assert os.environ["ROCKE_BACKEND"] == "cpp"
    assert observed_env and all(v == "cpp" for v in observed_env)


@pytest.mark.parametrize("bad_flag", ["false", 1, 0, None])
@pytest.mark.parametrize(
    "field_name",
    ["has_initial_state", "store_final_state", "prefetch_inputs", "overlay_lds"],
)
def test_strict_bool_trust_boundary_fused(field_name, bad_flag):
    """Both Python KdaChunkFusedSpec and C++ binding must reject non-bool flags identically."""
    with pytest.raises(ValueError) as py_exc:
        KdaChunkFusedSpec(**{field_name: bad_flag})  # type: ignore[arg-type]

    fields = asdict(KdaChunkFusedSpec())
    fields[field_name] = bad_flag
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx942_kda_chunk_fused_serialize_ir(fields, "gfx942")
    assert str(cpp_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("bad_flag", ["false", 1, 0, None])
@pytest.mark.parametrize("field_name", ["has_initial_state", "store_final_state"])
def test_strict_bool_trust_boundary_scan(field_name, bad_flag):
    """Both Python KdaChunkScanSpec and C++ binding must reject non-bool flags identically."""
    with pytest.raises(ValueError) as py_exc:
        KdaChunkScanSpec(**{field_name: bad_flag})  # type: ignore[arg-type]

    fields = asdict(KdaChunkScanSpec())
    fields[field_name] = bad_flag
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx942_kda_chunk_scan_serialize_ir(fields, "gfx942")
    assert str(cpp_exc.value) == str(py_exc.value)


def test_strict_int_trust_boundary_rejects_bool():
    """Both Python specs and C++ bindings must reject bool passed for int fields."""
    with pytest.raises(TypeError, match="min_occupancy must be an int"):
        KdaChunkScanSpec(min_occupancy=True)  # type: ignore[arg-type]
    scan_fields = asdict(KdaChunkScanSpec())
    scan_fields["min_occupancy"] = True
    with pytest.raises(TypeError, match="min_occupancy must be an int"):
        native.gfx942_kda_chunk_scan_serialize_ir(scan_fields, "gfx942")

    with pytest.raises(TypeError, match="head_k must be an int"):
        KdaChunkPrepSpec(head_k=True)  # type: ignore[arg-type]
    prep_fields = asdict(KdaChunkPrepSpec())
    prep_fields["head_k"] = True
    with pytest.raises(TypeError, match="head_k must be an int"):
        native.gfx942_kda_chunk_prep_serialize_ir(prep_fields, "gfx942")

    with pytest.raises(TypeError, match="chunk must be an int"):
        KdaTileSpec(chunk=True)  # type: ignore[arg-type]
    tile_fields = asdict(KdaChunkPrepSpec())
    tile_fields["tile"]["chunk"] = True
    with pytest.raises(TypeError, match="chunk must be an int"):
        native.gfx942_kda_chunk_prep_serialize_ir(tile_fields, "gfx942")


class _StrSubclass(str):
    """A ``str`` subclass: Python's spec code never checks the exact type."""


_SPEC_CLASSES = {
    "prep": KdaChunkPrepSpec,
    "fused": KdaChunkFusedSpec,
    "scan": KdaChunkScanSpec,
}


@pytest.mark.parametrize("mode", ["cpp", "both"])
@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
@pytest.mark.parametrize("field_name", ["dtype", "name"])
def test_str_subclass_fields_accepted_like_python(monkeypatch, mode, kind, field_name):
    """The Python spec accepts ``str`` subclasses for dtype/name (it only compares
    and formats them), so the C++ bridge must accept them and emit identical IR."""
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    plain = _SPEC_CLASSES[kind]()
    sub = replace(plain, **{field_name: _StrSubclass(getattr(plain, field_name))})
    assert type(getattr(sub, field_name)) is _StrSubclass

    py_ir = serialize(_BUILDERS[kind](plain, arch="gfx942"))
    assert serialize(_BUILDERS[kind](sub, arch="gfx942")) == py_ir

    fields = asdict(sub)
    assert type(fields[field_name]) is _StrSubclass
    assert (
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(fields, "gfx942")
        == py_ir
    )
    # The arch string goes through the same str rule.
    assert (
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(
            asdict(plain), _StrSubclass("gfx942")
        )
        == py_ir
    )

    res = _LOWERERS[kind](sub, arch="gfx942", want_ir=True)
    assert res.backend == mode
    assert res.ir_text == py_ir


@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
def test_str_subclass_unsupported_dtype_rejected_identically(kind):
    """A ``str`` subclass carrying an unsupported dtype is refused with the same
    text by Python and the C++ bridge, exactly as the plain ``str`` is."""
    spec = replace(_SPEC_CLASSES[kind](), dtype=_StrSubclass("fp16"))
    with pytest.raises(ValueError) as py_exc:
        _BUILDERS[kind](spec, arch="gfx942")
    with pytest.raises(ValueError) as plain_exc:
        _BUILDERS[kind](replace(spec, dtype="fp16"), arch="gfx942")
    assert str(py_exc.value) == str(plain_exc.value)

    with pytest.raises(ValueError) as cpp_exc:
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(asdict(spec), "gfx942")
    assert str(cpp_exc.value) == str(py_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        _LOWERERS[kind](spec, arch="gfx942", backend="cpp", want_ir=True)
    assert str(routed_exc.value) == str(py_exc.value)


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
        getattr(native, f"gfx942_kda_chunk_{kind}_{entry}")(fields, "gfx942")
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
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(fields, "gfx942")
    fields["head_k"] = _INT_MAX + 1
    with pytest.raises(NotImplementedError):
        getattr(native, f"gfx942_kda_chunk_{kind}_serialize_ir")(fields, "gfx942")


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1])
@pytest.mark.parametrize("kind", ["prep", "fused", "scan"])
def test_routed_outcome_for_ints_beyond_c_int_range(kind, value):
    """What the public lowerer raises for head_k beyond the C int range.

    ``python`` and ``both`` build with Python first, and the Python validator
    refuses the value with its ordinary ValueError before any bridge call, so
    ``both`` never reaches the bridge's NotImplementedError (and the two messages
    are the same). Only an explicit ``cpp`` route reaches the bridge."""
    spec = _SPEC_CLASSES[kind](head_k=value)
    prefix = f"invalid kda_chunk_{kind} spec for gfx942"
    messages = {}
    for mode in ("python", "both"):
        with pytest.raises(ValueError, match=prefix) as exc:
            _LOWERERS[kind](spec, arch="gfx942", backend=mode, want_ir=True)
        messages[mode] = str(exc.value)
    assert messages["python"] == messages["both"]
    with pytest.raises(NotImplementedError, match="head_k is outside the C int range"):
        _LOWERERS[kind](spec, arch="gfx942", backend="cpp", want_ir=True)


def test_binding_rejects_unexpected_fields():
    prep_fields = asdict(KdaChunkPrepSpec())
    prep_fields["unknown_knob"] = 1
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx942_kda_chunk_prep_serialize_ir(prep_fields, "gfx942")

    bad_tile = asdict(KdaChunkPrepSpec(tile=KdaTileSpec()))
    bad_tile["tile"]["bogus"] = 42
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx942_kda_chunk_prep_serialize_ir(bad_tile, "gfx942")


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_not_python_when_requested(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_kda_chunk_prep(KdaChunkPrepSpec(), arch="gfx942", want_ir=True)
    assert res.backend == mode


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
        build_kda_chunk_prep(spec, arch="gfx942")
    assert repr(text) in str(py_exc.value)

    with pytest.raises(ValueError) as cpp_exc:
        native.gfx942_kda_chunk_prep_serialize_ir(fields, "gfx942")
    assert str(cpp_exc.value) == str(py_exc.value)
    assert repr(text) in str(cpp_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        lower_kda_chunk_prep(spec, arch="gfx942", backend="cpp", want_ir=True)
    assert str(routed_exc.value) == str(py_exc.value)


def test_binding_rejects_partial_tile_or_spec_dict():
    fused = asdict(KdaChunkFusedSpec())
    del fused["tile"]["block_size"]
    with pytest.raises(TypeError, match="missing field 'block_size' in KdaTileSpec"):
        native.gfx942_kda_chunk_fused_serialize_ir(fused, "gfx942")
    prep = asdict(KdaChunkPrepSpec())
    del prep["head_k"]
    with pytest.raises(TypeError, match="missing field 'head_k' in KdaChunkPrepSpec"):
        native.gfx942_kda_chunk_prep_serialize_ir(prep, "gfx942")
