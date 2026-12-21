# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge & ROCKE_BACKEND=cpp|both tests for gfx950 gdn_decode."""

from __future__ import annotations

import concurrent.futures
import dataclasses as dc
import enum
import fractions
import inspect
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_LIB_ROOT = _TESTS_DIR.parent
for _p in (str(_LIB_ROOT), str(_TESTS_DIR), str(_TESTS_DIR / "parity")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rocke_library_engine as native  # noqa: E402
import test_gdn_decode_golden as golden  # noqa: E402
from gfx950_gdn_decode_emit import (  # noqa: E402
    _CASES,
    _CONFIGS,
    _GOLDEN_COUNT,
    _INVALID_INDICES,
    _VALID_CASE_IDS,
    _VALID_INDICES,
)
from kernels.gfx950.gdn_decode import (  # noqa: E402
    GdnDecodeSpec,
    build_gdn_decode,
    gdn_decode_spec_to_dict,
    is_valid_spec,
    lower_gdn_decode,
)
from rocke.core.ir_serialize import serialize  # noqa: E402
from rocke.core.lower_llvm import lower_kernel_to_llvm  # noqa: E402
from rocke.core.verify import verify  # noqa: E402

_REQUIRED_SYMBOLS = (
    "gfx950_gdn_decode_lower_llvm",
    "gfx950_gdn_decode_serialize_ir",
    "gfx950_gdn_decode_verify",
)

_BOOL_FIELDS = (
    "use_qk_l2norm",
    "fuse_gate",
    "simple",
    "fuse_conv",
    "fuse_out_norm",
    "dpp_reduce",
    "xcd_remap",
    "stream_rows",
    "interleave_cols",
    "conv_once",
    "norm_gate_once",
    "out_lds",
    "state_saddr",
)

_INT_FIELDS = (
    "num_k_heads",
    "num_v_heads",
    "head_k_dim",
    "head_v_dim",
    "wave_size",
    "num_warps",
    "warp_threads_k",
    "blocks_per_v_dim",
    "waves_per_eu",
)


class _Str(str):
    pass


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if any gfx950 gdn_decode binding symbol is absent."""
    missing = [sym for sym in _REQUIRED_SYMBOLS if not hasattr(native, sym)]
    assert not missing, f"rocke_library_engine missing symbols: {missing}"


def test_parity_emitter_covers_all_golden_cases():
    """The parity emitter's valid cases must cover 100% of test_gdn_decode_golden._cases()."""
    golden_cases = golden._cases()
    golden_ids = set(golden_cases.keys())
    valid_ids = set(_VALID_CASE_IDS)
    assert (
        golden_ids <= valid_ids
    ), f"golden cases missing from gfx950_gdn_decode_emit: {sorted(golden_ids - valid_ids)}"

    # Verify every golden case ID matches its exact GdnDecodeSpec in _CASES.
    by_id = {_CASES[i][0]: _CASES[i][1] for i in _VALID_INDICES}
    for cid, fn in golden_cases.items():
        expected_spec = getattr(fn, "spec", None)
        if expected_spec is None:
            expected_spec = inspect.signature(fn).parameters["spec"].default
        assert by_id[cid] == expected_spec, f"spec drift for golden case {cid!r}"


def test_all_valid_configs_binding_and_backend_routing():
    """Every valid config (every golden case + extra valid) matches Python byte-for-byte."""
    for index in _VALID_INDICES:
        spec, arch = _CONFIGS[index]
        k = build_gdn_decode(spec, arch=arch)
        py_ll = lower_kernel_to_llvm(k, arch=arch, backend="python")
        py_ir = serialize(k)
        py_diags = [str(d) for d in verify(k)]

        sd = gdn_decode_spec_to_dict(spec)
        assert (
            native.gfx950_gdn_decode_lower_llvm(sd, arch) == py_ll
        ), f"ll mismatch at {index}"
        assert (
            native.gfx950_gdn_decode_serialize_ir(sd, arch) == py_ir
        ), f"ir mismatch at {index}"
        assert (
            native.gfx950_gdn_decode_verify(sd, arch) == py_diags
        ), f"verify mismatch at {index}"

    # Verify ROCKE_BACKEND=cpp and ROCKE_BACKEND=both routing across representative + golden cases.
    routed_indices = sorted(
        set(_VALID_INDICES[::17])
        | {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, _GOLDEN_COUNT - 1, _VALID_INDICES[-1]}
    )
    for index in routed_indices:
        spec, arch = _CONFIGS[index]
        k = build_gdn_decode(spec, arch=arch)
        py_ll = lower_kernel_to_llvm(k, arch=arch, backend="python")
        py_ir = serialize(k)
        for backend in ("cpp", "both"):
            res = lower_gdn_decode(spec, arch=arch, backend=backend, want_ir=True)
            assert res.backend == backend
            assert res.llvm_text == py_ll
            assert res.ir_text == py_ir


@pytest.mark.parametrize("index", _INVALID_INDICES)
def test_invalid_configs_rejected_identically(index):
    """Every reachable invalid-spec refusal matches Python ValueError text byte-for-byte."""
    spec, arch = _CONFIGS[index]
    with pytest.raises(ValueError) as py_exc:
        build_gdn_decode(spec, arch=arch)

    sd = gdn_decode_spec_to_dict(spec)
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_lower_llvm(sd, arch)
    assert str(cpp_exc.value) == str(py_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        lower_gdn_decode(spec, arch=arch, backend="cpp")
    assert str(routed_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("bad_flag", [1, 0, None, "true", "false", np.bool_(True)])
@pytest.mark.parametrize("field_name", _BOOL_FIELDS)
def test_strict_bool_flag_rejection_parity(field_name, bad_flag):
    """Non-bool flags (1, 0, None, 'true', 'false', numpy.bool_) must be rejected identically."""
    spec = dc.replace(GdnDecodeSpec(), **{field_name: bad_flag})
    with pytest.raises(ValueError) as py_exc:
        build_gdn_decode(spec, arch="gfx950")

    sd = gdn_decode_spec_to_dict(spec)
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_lower_llvm(sd, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)

    with pytest.raises(ValueError) as ir_exc:
        native.gfx950_gdn_decode_serialize_ir(sd, "gfx950")
    assert str(ir_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("bad_int", [True, False, 1.0, "4", None])
@pytest.mark.parametrize("field_name", _INT_FIELDS)
def test_strict_int_rejection_parity(field_name, bad_int):
    """Bools-as-ints, floats, strings, and None must be rejected identically on int fields."""
    spec = dc.replace(GdnDecodeSpec(), **{field_name: bad_int})
    with pytest.raises(ValueError) as py_exc:
        build_gdn_decode(spec, arch="gfx950")

    sd = gdn_decode_spec_to_dict(spec)
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_lower_llvm(sd, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)


@pytest.mark.parametrize("backend", ["python", "cpp", "both"])
@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 1 << 40])
@pytest.mark.parametrize("field_name", _INT_FIELDS)
def test_int_beyond_int32_refused_alike(field_name, value, backend):
    """An int the C spec cannot hold gets the bridge's text from every engine."""
    spec = dc.replace(GdnDecodeSpec(), **{field_name: value})
    want = f"{field_name} out of 32-bit int range, got {value!r}"
    assert is_valid_spec(spec) == (False, want)
    with pytest.raises(ValueError) as exc:
        lower_gdn_decode(spec, arch="gfx950", backend=backend)
    assert str(exc.value) == f"invalid gdn_decode spec for gfx950: {want}"


@pytest.mark.parametrize("value", [2**31 - 1, -(2**31)])
@pytest.mark.parametrize("field_name", _INT_FIELDS)
def test_int32_edges_are_not_range_refused(field_name, value):
    """The int32 edges pass the range rule (a later rule may still refuse them)."""
    spec = dc.replace(GdnDecodeSpec(), **{field_name: value})
    assert "32-bit int range" not in is_valid_spec(spec)[1]
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_verify(gdn_decode_spec_to_dict(spec), "gfx950")
    assert "32-bit int range" not in str(cpp_exc.value)


class _HeadCount(enum.IntEnum):
    FOUR = 4
    EIGHT = 8


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_k_heads": np.int64(4), "num_v_heads": np.int32(8)},
        {"num_k_heads": _HeadCount.FOUR, "num_v_heads": _HeadCount.EIGHT},
        {"lower_bound": fractions.Fraction(-5, 1)},
        {"lower_bound": np.float64(-5.0)},
        {
            "num_k_heads": np.int64(4),
            "num_v_heads": _HeadCount.EIGHT,
            "lower_bound": fractions.Fraction(-10, 2),
        },
        {"gate_kind": "gdn", "lower_bound": fractions.Fraction(10**400, 1)},
        {
            "gate_kind": "kda",
            "fuse_gate": True,
            "lower_bound": fractions.Fraction(-5, 2),
        },
        {
            "gate_kind": "kda",
            "fuse_gate": False,
            "lower_bound": fractions.Fraction(10**400, 1),
        },
    ],
    ids=[
        "np_int64_int32",
        "int_enum",
        "fraction_lower_bound",
        "np_float64_lower_bound",
        "mixed_integral_real",
        "gdn_huge_fraction_lower_bound",
        "kda_active_fraction_nondefault_lower_bound",
        "kda_nofg_huge_fraction_lower_bound",
    ],
)
def test_numbers_integral_and_real_positive_parity(overrides):
    """Non-bool numbers.Integral and numbers.Real values match Python byte-for-byte."""
    spec = dc.replace(GdnDecodeSpec(), **overrides)
    k = build_gdn_decode(spec, arch="gfx950")
    py_ll = lower_kernel_to_llvm(k, arch="gfx950", backend="python")
    py_ir = serialize(k)

    sd = gdn_decode_spec_to_dict(spec)
    assert native.gfx950_gdn_decode_lower_llvm(sd, "gfx950") == py_ll
    assert native.gfx950_gdn_decode_serialize_ir(sd, "gfx950") == py_ir
    for backend in ("cpp", "both"):
        res = lower_gdn_decode(spec, arch="gfx950", backend=backend, want_ir=True)
        assert res.backend == backend
        assert res.llvm_text == py_ll
        assert res.ir_text == py_ir


def test_binding_strict_real_str_and_unexpected_fields():
    base = gdn_decode_spec_to_dict(GdnDecodeSpec())

    # bool / str / None for lower_bound
    for bad_lb in (True, False, "-5.0", None):
        spec = GdnDecodeSpec(lower_bound=bad_lb)
        with pytest.raises(ValueError) as py_exc:
            build_gdn_decode(spec, arch="gfx950")
        with pytest.raises(ValueError) as cpp_exc:
            native.gfx950_gdn_decode_lower_llvm(gdn_decode_spec_to_dict(spec), "gfx950")
        assert str(cpp_exc.value) == str(py_exc.value)

    # Active KDA fuse_gate=True with overflowing Fraction matches Python OverflowError
    kda_overflow = GdnDecodeSpec(
        gate_kind="kda", fuse_gate=True, lower_bound=fractions.Fraction(10**400, 1)
    )
    with pytest.raises(OverflowError) as py_ovf:
        build_gdn_decode(kda_overflow, arch="gfx950")
    with pytest.raises(OverflowError) as cpp_ovf:
        native.gfx950_gdn_decode_lower_llvm(
            gdn_decode_spec_to_dict(kda_overflow), "gfx950"
        )
    # Active KDA fuse_gate=True with underflowing-to-zero negative Fraction rejects identically
    kda_underflow = GdnDecodeSpec(
        gate_kind="kda", fuse_gate=True, lower_bound=fractions.Fraction(-1, 10**400)
    )
    with pytest.raises(ValueError) as py_uf:
        build_gdn_decode(kda_underflow, arch="gfx950")
    with pytest.raises(ValueError) as cpp_uf:
        native.gfx950_gdn_decode_lower_llvm(
            gdn_decode_spec_to_dict(kda_underflow), "gfx950"
        )
    assert str(cpp_uf.value) == str(py_uf.value)
    for backend in ("cpp", "both"):
        with pytest.raises(ValueError) as routed_uf:
            lower_gdn_decode(kda_underflow, arch="gfx950", backend=backend)
        assert str(routed_uf.value) == str(py_uf.value)
    assert str(cpp_ovf.value) == str(py_ovf.value)
    with pytest.raises(OverflowError) as cpp_ir_ovf:
        native.gfx950_gdn_decode_serialize_ir(
            gdn_decode_spec_to_dict(kda_overflow), "gfx950"
        )
    assert str(cpp_ir_ovf.value) == str(py_ovf.value)

    # str subclass for row_loads (type(v) is str -> PyUnicode_CheckExact)
    sub_spec = GdnDecodeSpec(row_loads=_Str("late"))
    with pytest.raises(ValueError) as py_exc:
        build_gdn_decode(sub_spec, arch="gfx950")
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_lower_llvm(gdn_decode_spec_to_dict(sub_spec), "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)

    # Non-str hints
    for hint_field in ("state_load_hint", "state_store_hint", "row_loads"):
        for bad_hint in (None, True, 1):
            sp = dc.replace(GdnDecodeSpec(), **{hint_field: bad_hint})
            with pytest.raises(ValueError) as py_exc:
                build_gdn_decode(sp, arch="gfx950")
            with pytest.raises(ValueError) as cpp_exc:
                native.gfx950_gdn_decode_lower_llvm(
                    gdn_decode_spec_to_dict(sp), "gfx950"
                )
            assert str(cpp_exc.value) == str(py_exc.value)

    # Unexpected field
    extra = dict(base, unknown_extra_field=1)
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx950_gdn_decode_serialize_ir(extra, "gfx950")

    # Embedded NUL in arch or string field
    with pytest.raises(ValueError, match="NUL"):
        native.gfx950_gdn_decode_serialize_ir(base, "gfx950\x00bad")
    bad_name = dict(base, name="bad\x00name")
    with pytest.raises(ValueError, match="NUL"):
        native.gfx950_gdn_decode_serialize_ir(bad_name, "gfx950")

    # Overflowing integer field
    huge = dict(base, num_k_heads=1 << 40)
    with pytest.raises(ValueError, match="32-bit int range"):
        native.gfx950_gdn_decode_serialize_ir(huge, "gfx950")


@pytest.mark.parametrize("backend", ["python", "cpp", "both"])
@pytest.mark.parametrize("bad_lb", ["-5", "-5.0", "nan", "abc", True, False])
def test_str_or_bool_lower_bound_refused_alike(backend, bad_lb):
    """A str or bool lower_bound is refused with one text by every engine and
    never coerced into a kernel name (``"-5"`` must not name the default kernel).
    """
    spec = GdnDecodeSpec(gate_kind="kda", lower_bound=bad_lb)
    want = f"lower_bound must be a real number, got {bad_lb!r}"
    assert is_valid_spec(spec) == (False, want)
    with pytest.raises(ValueError) as exc:
        lower_gdn_decode(spec, arch="gfx950", backend=backend)
    assert str(exc.value) == f"invalid gdn_decode spec for gfx950: {want}"
    with pytest.raises(ValueError) as name_exc:
        spec.kernel_name()
    assert str(name_exc.value) == want


# lower_bound -> expected kernel_name token. ``:g`` where it round-trips (every
# name recorded before this rule), all 17 digits where it does not.
_LOWER_BOUND_TOKENS = {
    -1.0: "lb-1",
    -1.0000001: "lb-1.0000001000000001",
    -1e-07: "lb-1e-07",
    -1.0000001e-05: "lb-1.0000001e-05",
    -123456.7: "lb-123456.7",
    -3.5: "lb-3.5",
}


@pytest.mark.parametrize("lower_bound", list(_LOWER_BOUND_TOKENS))
def test_lower_bound_name_token_matches_in_both_engines(lower_bound):
    """The emitted kernel's name is the Python kernel_name, in both engines."""
    spec = GdnDecodeSpec(gate_kind="kda", lower_bound=lower_bound)
    name = spec.kernel_name()
    assert _LOWER_BOUND_TOKENS[lower_bound] in name.split("_")
    py_ll = lower_kernel_to_llvm(
        build_gdn_decode(spec), arch="gfx950", backend="python"
    )
    cpp_ll = native.gfx950_gdn_decode_lower_llvm(
        gdn_decode_spec_to_dict(spec), "gfx950"
    )
    assert f"@{name}(" in py_ll
    assert f"@{name}(" in cpp_ll


def test_lower_bounds_differing_in_the_seventh_digit_get_different_names():
    """-1.0 and -1.0000001 share ``:g`` yet emit different gate constants."""

    def names(lb):
        spec = GdnDecodeSpec(gate_kind="kda", lower_bound=lb)
        ll = native.gfx950_gdn_decode_lower_llvm(
            gdn_decode_spec_to_dict(spec), "gfx950"
        )
        return spec.kernel_name(), re.search(r"@(rocke_gdn_decode[^(]*)\(", ll).group(1)

    py_a, cpp_a = names(-1.0)
    py_b, cpp_b = names(-1.0000001)
    assert py_a != py_b
    assert cpp_a != cpp_b
    assert (py_a, py_b) == (cpp_a, cpp_b)


_SPEC_FIELDS = tuple(f.name for f in dc.fields(GdnDecodeSpec))


def test_spec_dict_has_one_key_per_dataclass_field():
    assert tuple(gdn_decode_spec_to_dict(GdnDecodeSpec())) == _SPEC_FIELDS


@pytest.mark.parametrize("entry", ["lower_llvm", "serialize_ir", "verify"])
@pytest.mark.parametrize("field_name", _SPEC_FIELDS)
def test_binding_refuses_a_dict_missing_any_field(field_name, entry):
    """A forgotten key must not fall back to the C default (a different kernel)."""
    sd = gdn_decode_spec_to_dict(GdnDecodeSpec())
    del sd[field_name]
    with pytest.raises(TypeError, match=f"missing field '{field_name}'"):
        getattr(native, f"gfx950_gdn_decode_{entry}")(sd, "gfx950")


def test_binding_expected_fields_equal_the_dataclass_fields():
    """Read the engine's required key set from its refusals; it must be the spec's."""
    sd = {}
    while True:
        with pytest.raises(Exception) as exc:
            native.gfx950_gdn_decode_verify(sd, "gfx950")
        m = re.fullmatch(r"missing field '(\w+)' in GdnDecodeSpec", str(exc.value))
        if m is None:
            break
        assert m.group(1) not in sd
        sd[m.group(1)] = None
    assert set(sd) == set(_SPEC_FIELDS)


def test_concurrent_thread_safety():
    """Concurrent threads lowering through python/cpp/both must stay race-free and identical."""
    indices = [0, 1, 3, 6, 10, 15, 25, 40]
    expected = {}
    for idx in indices:
        spec, arch = _CONFIGS[idx]
        expected[idx] = lower_kernel_to_llvm(
            build_gdn_decode(spec, arch=arch), arch=arch, backend="python"
        )

    env_before = os.environ.get("ROCKE_BACKEND")

    def worker(task_id: int):
        idx = indices[task_id % len(indices)]
        spec, arch = _CONFIGS[idx]
        backend = ("cpp", "both", "python")[task_id % 3]
        res = lower_gdn_decode(spec, arch=arch, backend=backend)
        assert res.backend == backend
        assert res.llvm_text == expected[idx]
        return task_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(48)))
    assert results == list(range(48))
    assert os.environ.get("ROCKE_BACKEND") == env_before


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_not_python_when_requested(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_gdn_decode(GdnDecodeSpec(), arch="gfx950")
    assert res.backend == mode


# Text whose repr() CPython decides with its Unicode tables: the knob refusals
# carry ``{value!r}``, so the native text must escape the same code points.
_NONPRINTABLE_TEXTS = [
    "late\u00a0",
    "late\u2028",
    "\u00ad",
    "late\u200b",
    "\ufeff",
    "\ue000",
    "\U0010ffff",
    "\u0378",
    "e\u0301",
    "\U0001f600",
    "'\u00a0\"",
]


@pytest.mark.parametrize("text", _NONPRINTABLE_TEXTS, ids=ascii)
@pytest.mark.parametrize("field_name", ["row_loads", "state_load_hint", "gate_kind"])
def test_refusal_repr_is_cpythons_for_nonprintable_text(field_name, text):
    """``{value!r}`` in a refusal: the native text equals Python's, escapes and all."""
    spec = dc.replace(GdnDecodeSpec(), **{field_name: text})
    with pytest.raises(ValueError) as py_exc:
        build_gdn_decode(spec, arch="gfx950")
    assert repr(text) in str(py_exc.value)

    sd = gdn_decode_spec_to_dict(spec)
    with pytest.raises(ValueError) as cpp_exc:
        native.gfx950_gdn_decode_lower_llvm(sd, "gfx950")
    assert str(cpp_exc.value) == str(py_exc.value)
    assert repr(text) in str(cpp_exc.value)

    with pytest.raises(ValueError) as routed_exc:
        lower_gdn_decode(spec, arch="gfx950", backend="cpp")
    assert str(routed_exc.value) == str(py_exc.value)
