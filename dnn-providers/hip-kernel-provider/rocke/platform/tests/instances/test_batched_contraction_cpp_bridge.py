# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the batched
contraction twin (``rocke_engine.batched_contraction_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not a
skip. ``test_missing_engine_fails_under_cpp`` also pins that the cpp route raises
``BackendError`` (never falls back to Python) when the engine cannot be imported.
Every routed test below goes through a counting spy on
``rocke.core.backend.import_engine``: the twin was selected when the spy was
called, and ``backend="python"`` never calls it.

Argument types, per field. The Python specs are plain dataclasses that nothing
validates at construction (``__post_init__`` only derives ``block_size``), and the
builder reads each field the way Python does, so the bridge does not decide from
the type: a spec in the strict domain goes to the engine as it is, any other spec
runs Python's own builder first (its exact exception, when it refuses), and a spec
Python accepts is carried as plain ints / bools / strs after the Python builder has
proven that the carried spec gives the same result (``NotImplementedError``
otherwise). The data-driven matrix (``test_batched_contraction_cpp_matrix.py``)
holds every (field, probe value) to that; what each field goes through in Python:

tile.tile_m, tile_n, tile_k   ``divmod`` by ``warp * warp_tile`` / ``warp_tile_k``
        (ValueError "not divisible" with the numbers in the text; a float or
        Decimal divides, ``None`` / str are the operator's TypeError), a
        non-positive value is the validator's "block too small" / "not
        divisible", ``kernel_name`` formats it (``t64.0x...`` for a float).
tile.warp_m, warp_n           ``warp * warp_tile`` and ``block_size = warp_m *
        warp_n * warp_k * wave_size``: a zero is ZeroDivisionError ("integer
        modulo by zero"), a bool is 1 / 0, an int subclass formats as its value.
tile.warp_k, warp_tile_*      only through the MFMA atom check ("unsupported fp16
        warp_tile (m, n, k) on <arch>") and the name; a bool or float is carried
        only when the name text is unchanged.
wave_size, block_size         ``__post_init__`` derives ``block_size`` with
        ``int()`` (TypeError / ValueError / OverflowError at construction for
        None, a non-numeric str, NaN, inf); the validator compares
        "block_size N != warp_m*warp_n*wave_size = M" and the arch's wave size.
name                          only formatted (``f"{name}_b{tag}"``): any object
        builds, its text is the prefix; NUL / a lone surrogate cannot be a C
        string (NotImplementedError).
batch_shape                   any iterable of numbers: ``any(d <= 0)`` (a str is the
        operator's TypeError), ``math.prod`` for the count, ``str(d)`` per dim
        for the tag ("2x3", "scalar" for an empty shape, "64.0x3" for a float).
        An int subclass / numpy integer is carried; a float or bool dim is part
        of the name, so it is NotImplementedError; a single-use iterator has no
        stable value (Python's own calls consume it).
trait.pipeline, scheduler, epilogue
        compared to the known names by ``==`` and formatted into the kernel name
        (a str subclass is a str; a non-str is formatted; any text builds,
        a name unknown to the builder falls through to the defaults).
trait.<flag>                  truthiness (``if trait.pad_m``): any object is
        carried as ``bool(value)``; a flag the builder never reads takes any.
trait.<int>                   only where the builder reads it (chiplet_*, split_k
        ...): a number is carried as ``int(value)`` when it is a C int; unread,
        any object.
trait.waves_per_eu            ``int()`` in the lowering and a float / int attribute
        in the IR: a float is carried for ``.ll`` and refused for the IR.
arch                          ``ArchTarget.from_gfx``: a dict lookup; unknown or
        unhashable is the KeyError text whole (289+ characters, carried in a
        caller buffer: the builder's 256-byte record would cut it).

The documented gap of the twin (a ``NotImplementedError`` ending "use the python
backend") is only a value Python accepts that a C int or C string cannot carry
without changing what Python emits: a float / bool dimension that is part of the
kernel name, a NUL or a lone surrogate in a C string, a single-use iterator batch
shape, an integer outside a C int where the builder reads it, a derived block size
no C int holds, and a launch grid whose z extent is outside a C int. Every C int
is carried over its whole domain (``test_batched_contraction_cpp_bounds.py`` probes
each power-of-two boundary): the twin's 32-bit arithmetic does what Python does.
"""

from __future__ import annotations

import importlib
import re
import os
import sys

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.common.batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    flatten_batch_strides,
    is_valid_spec,
)
from rocke.instances.common.batched_contraction_bridge import (
    batched_contraction_flatten_batch_strides_routed,
    batched_contraction_grid_routed,
    batched_contraction_is_valid,
    batched_contraction_kernel_name,
    batched_contraction_native_args,
    batched_contraction_spec_to_dict,
    lower_batched_contraction,
)
from rocke.instances.common.gemm_universal import TileSpec, TraitSpec

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from batched_contraction_emit import _spec as _parity_spec  # noqa: E402

_REQUIRED_SYMBOLS = (
    "batched_contraction_lower_llvm",
    "batched_contraction_serialize_ir",
    "batched_contraction_verify",
    "batched_contraction_is_valid",
    "batched_contraction_kernel_name",
    "batched_contraction_grid",
    "batched_contraction_flatten_batch_strides",
)

# The parity driver's configs: 0..16 and 25, 26 (control characters in the name)
# build, 17..24 are refused.
_VALID_INDICES = [*range(17), 25, 26]
_REFUSED_INDICES = list(range(17, 25))


class _Int(int):
    pass


class _Str(str):
    pass


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, "gfx950")


def _tile(**kw):
    base = dict(
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
    )
    base.update(kw)
    return TileSpec(**base)


def _spec(**kw):
    kw.setdefault("tile", _tile())
    kw.setdefault("batch_shape", (2, 3))
    return BatchedContractionSpec(**kw)


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


@pytest.fixture
def engine_calls(monkeypatch):
    """A counting spy on ``import_engine``: the twin was selected iff it ran."""
    calls = []
    real = backend_mod.import_engine

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(backend_mod, "import_engine", spy)
    return calls


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index, engine_calls):
    spec, arch = _case(index)
    fields = batched_contraction_spec_to_dict(spec)

    py_kernel = build_batched_contraction(spec, arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.batched_contraction_serialize_ir(fields, arch) == py_ir
    assert native.batched_contraction_lower_llvm(fields, arch) == py_ll
    assert list(native.batched_contraction_verify(fields, arch)) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_batched_contraction(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        before = len(engine_calls)
        r = lower_batched_contraction(spec, arch=arch, backend=mode, want_ir=True)
        assert (r.backend, r.ir_text, r.llvm_text) == (mode, py_ir, py_ll)
        assert len(engine_calls) > before, f"the twin was not selected under {mode}"

    before = len(engine_calls)
    r = lower_batched_contraction(spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)
    assert len(engine_calls) == before, "backend='python' must not reach the engine"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_host_side_entries_route_through_the_twin(index, engine_calls):
    spec, arch = _case(index)
    for mode in ("cpp", "both"):
        before = len(engine_calls)
        assert batched_contraction_is_valid(spec, arch, backend=mode) == is_valid_spec(
            spec, arch
        )
        assert batched_contraction_kernel_name(spec, backend=mode) == spec.kernel_name()
        assert batched_contraction_grid_routed(
            spec, 100, 200, backend=mode
        ) == batched_contraction_grid(spec, 100, 200)
        assert (
            len(engine_calls) >= before + 3
        ), f"the twin was not selected under {mode}"
    before = len(engine_calls)
    assert batched_contraction_kernel_name(spec, backend="python") == spec.kernel_name()
    assert batched_contraction_is_valid(spec, arch, backend="python") == is_valid_spec(
        spec, arch
    )
    assert len(engine_calls) == before


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps apart)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        native_irs.add(
            native.batched_contraction_serialize_ir(
                batched_contraction_spec_to_dict(spec), arch
            )
        )
        python_irs.add(serialize(build_batched_contraction(spec, arch)))
    assert native_irs == python_irs
    assert len(native_irs) >= 15


@pytest.mark.parametrize("index", _REFUSED_INDICES)
def test_refusals_identical(index, engine_calls):
    spec, arch = _case(index)
    expected = _python_error(lambda: build_batched_contraction(spec, arch))
    assert isinstance(expected, ValueError)

    # The validity verdict, whole, through the twin.
    ok, why = is_valid_spec(spec, arch)
    assert not ok
    for mode in ("cpp", "both"):
        assert batched_contraction_is_valid(spec, arch, backend=mode) == (ok, why)

    # Native, from the field dict, and routed.
    fields = batched_contraction_spec_to_dict(spec)
    for entry in (
        native.batched_contraction_serialize_ir,
        native.batched_contraction_lower_llvm,
        native.batched_contraction_verify,
    ):
        _same_error(_python_error(lambda: entry(fields, arch)), expected)
    for mode in ("cpp", "both"):
        before = len(engine_calls)
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch=arch, backend=mode)
            ),
            expected,
        )
        if mode == "cpp":
            assert len(engine_calls) > before, "the cpp refusal came from the twin"


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    spec = _spec()
    expected = _python_error(lambda: build_batched_contraction(spec, "gfx000"))
    assert len(str(expected)) > 255
    fields = batched_contraction_spec_to_dict(spec)
    got = _python_error(
        lambda: native.batched_contraction_serialize_ir(fields, "gfx000")
    )
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')
    got = _python_error(
        lambda: lower_batched_contraction(spec, arch="gfx000", backend="cpp")
    )
    _same_error(got, expected)
    ok, why = batched_contraction_is_valid(spec, "gfx000", backend="cpp")
    assert (ok, why) == is_valid_spec(spec, "gfx000") and len(why) > 255


@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX950",
        "gfx950 ",
        "gfx" + "9" * 2000,
        "gfx" + "9" * 100000,
        "gfx\u00e9\u2603" * 500,
        # repr escaping, two layers deep (repr(arch) inside the KeyError text)
        "gfx'x",
        'gfx"x',
        "gfx'x\"y",
        "gfx\\x",
        "gfx\nx",
        "gfx\x01x",
        "gfx\x7fx",
        "gfx\u2028x",
    ],
)
def test_unknown_arch_text_for_any_arch(arch, engine_calls):
    spec = _spec()
    expected = _python_error(lambda: build_batched_contraction(spec, arch))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch=arch, backend=mode)
            ),
            expected,
        )
    assert batched_contraction_is_valid(spec, arch, backend="cpp") == is_valid_spec(
        spec, arch
    )


@pytest.mark.parametrize(
    "arch", ["gfx\0x", "gfx\ud800x"], ids=["NUL", "lone surrogate"]
)
def test_arch_with_nul_or_surrogate_is_the_python_refusal(arch):
    spec = _spec()
    expected = _python_error(lambda: build_batched_contraction(spec, arch))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch=arch, backend=mode)
            ),
            expected,
        )
    # The direct binding cannot carry it and says so (the validity gate refuses
    # a target no gfx name equals).
    fields = batched_contraction_spec_to_dict(spec)
    with pytest.raises(ValueError, match="unknown gfx target"):
        native.batched_contraction_serialize_ir(fields, arch)


@pytest.mark.parametrize(
    "name",
    [
        "bc",
        "a" * 5000,
        "a" * 100000,
        "n\u00e9m\u00e9",
        "n\U0001f600",
        "a'b\"c",
        "a\nb",
        "a\x01\x7fb",
        "a b/c",
        "",
        "\u2028",
        _Str("bc_str"),
    ],
    ids=lambda v: repr(v)[:24],
)
def test_names_of_any_length_and_characters(name, engine_calls):
    spec = _spec(name=name)
    py_ir = serialize(build_batched_contraction(spec, "gfx950"))
    py_ll = lower_kernel_to_llvm(
        build_batched_contraction(spec, "gfx950"), arch="gfx950", backend="python"
    )
    for mode in ("cpp", "both"):
        r = lower_batched_contraction(spec, arch="gfx950", backend=mode, want_ir=True)
        assert (r.ir_text, r.llvm_text) == (py_ir, py_ll)
        assert batched_contraction_kernel_name(spec, backend=mode) == spec.kernel_name()


@pytest.mark.parametrize("name", ["a\0b", "a\ud800b"], ids=["NUL", "lone surrogate"])
def test_name_a_c_string_cannot_carry(name):
    spec = _spec(name=name)
    build_batched_contraction(spec, "gfx950")  # Python builds it
    for mode in ("cpp", "both"):
        with pytest.raises(NotImplementedError, match="use the python backend"):
            lower_batched_contraction(spec, arch="gfx950", backend=mode)
    with pytest.raises(NotImplementedError, match="use the python backend"):
        batched_contraction_kernel_name(spec, backend="cpp")


@pytest.mark.parametrize("field", ["pipeline", "scheduler", "epilogue"])
def test_trait_strings_of_any_length(field, engine_calls):
    spec = _spec(trait=TraitSpec(**{field: "x" * 5000}))
    assert batched_contraction_kernel_name(spec, backend="cpp") == spec.kernel_name()
    py_ir = serialize(build_batched_contraction(spec, "gfx950"))
    r = lower_batched_contraction(spec, arch="gfx950", backend="cpp", want_ir=True)
    assert r.ir_text == py_ir


def test_batch_shapes_sweep(engine_calls):
    for shape in [(), (1,), (4,), (3, 2), (2, 3, 2), (1, 1, 1, 1), (8, 4, 2), [2, 3]]:
        spec = _spec(batch_shape=shape)
        assert (
            batched_contraction_kernel_name(spec, backend="both") == spec.kernel_name()
        )
        assert batched_contraction_grid_routed(
            spec, 100, 200, backend="both"
        ) == batched_contraction_grid(spec, 100, 200)
        py = serialize(build_batched_contraction(spec, "gfx950"))
        got = lower_batched_contraction(
            spec, arch="gfx950", backend="cpp", want_ir=True
        )
        assert got.ir_text == py


# ---------------------------------------------------- argument types, both ways


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile=_tile(tile_m=_Int(64))),
        dict(tile=_tile(warp_m=_Int(2), warp_n=_Int(2))),
        dict(tile=_tile(tile_k=_Int(32), warp_tile_k=_Int(16))),
        dict(wave_size=_Int(64)),
        dict(block_size=_Int(256)),
        dict(batch_shape=(_Int(2), _Int(3))),
        dict(batch_shape=[2, 3]),
        dict(trait=TraitSpec(pipeline=_Str("mem"), epilogue=_Str("default"))),
        dict(trait=TraitSpec(pad_m=1, persistent=0)),
        dict(trait=TraitSpec(chiplet_wgm=None)),
        dict(name=_Str("x")),
    ],
    ids=lambda v: str(sorted(v))[:40],
)
def test_values_python_accepts_give_identical_output(kwargs, engine_calls):
    spec = _spec(**kwargs)
    py = serialize(build_batched_contraction(spec, "gfx950"))
    for mode in ("cpp", "both"):
        r = lower_batched_contraction(spec, arch="gfx950", backend=mode, want_ir=True)
        assert r.ir_text == py


@pytest.mark.parametrize(
    "tile_kwargs",
    [
        dict(tile_m=None),
        dict(tile_m="64"),
        dict(tile_m=b"64"),
        dict(tile_m=64.5),
        dict(tile_m=[64]),
        dict(warp_m=0),
        dict(warp_n=0),
        dict(warp_m=-1),
        dict(warp_tile_k=0),
        dict(tile_k=30),
        dict(tile_m=0),
        dict(tile_m=-64),
        dict(tile_m=2**40),
        dict(tile_m=65),
        dict(warp_tile_m=2**31),
    ],
    ids=lambda v: str(v),
)
def test_values_python_rejects_give_the_identical_error(tile_kwargs, engine_calls):
    spec = _spec(tile=_tile(**tile_kwargs))
    expected = _python_error(lambda: build_batched_contraction(spec, "gfx950"))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch="gfx950", backend=mode)
            ),
            expected,
        )
    # The validity verdict is Python's too, except for a spec Python calls valid
    # that only fails in the build (warp_m=-1): its value cannot be carried.
    py_verdict = _outcome(lambda: is_valid_spec(spec, "gfx950"))
    got = batched_contraction_is_valid_or_error(spec, "cpp")
    assert got == py_verdict or (got[0] == "err" and got[1] is NotImplementedError)


def _outcome(fn):
    try:
        return ("ok", fn())
    except BaseException as e:  # noqa: BLE001
        return ("err", type(e), str(e))


def batched_contraction_is_valid_or_error(spec, mode):
    return _outcome(lambda: batched_contraction_is_valid(spec, "gfx950", backend=mode))


def test_ctor_errors_never_reach_the_router():
    for kwargs in (
        dict(wave_size=None),
        dict(wave_size="x"),
        dict(wave_size=float("nan")),
    ):
        with pytest.raises((TypeError, ValueError)):
            _spec(**kwargs)


@pytest.mark.parametrize(
    "dims",
    [(True, True), (2.0, 3.0), (2, 3.5), ("2", "3")],
    ids=lambda v: repr(v),
)
def test_batch_dims_that_are_part_of_the_name(dims):
    spec = _spec(batch_shape=dims)
    py = _outcome(lambda: serialize(build_batched_contraction(spec, "gfx950")))
    got = _outcome(
        lambda: lower_batched_contraction(
            spec, arch="gfx950", backend="cpp", want_ir=True
        ).ir_text
    )
    if py[0] == "err":
        assert got == py
    else:
        assert got[0] == "err" and got[1] is NotImplementedError
        assert "use the python backend" in got[2]


def test_a_single_use_iterator_batch_shape_is_not_carried():
    spec = _spec(batch_shape=iter((2, 3)))
    with pytest.raises(NotImplementedError, match="single-use iterator"):
        batched_contraction_kernel_name(spec, backend="cpp")


def test_a_launch_grid_past_a_c_int_is_not_carried():
    spec = _spec(batch_shape=(1 << 20, 1 << 20))
    assert batched_contraction_grid(spec, 100, 200) == (4, 2, 1 << 40)
    with pytest.raises(NotImplementedError, match="z extent"):
        batched_contraction_grid_routed(spec, 100, 200, backend="cpp")


@pytest.mark.parametrize(
    "fields, exc, text",
    [
        ({"tile": {"tile_m": 64.0}}, TypeError, "tile.tile_m must be an int"),
        ({"tile": {"tile_m": True}}, TypeError, "tile.tile_m must be an int"),
        ({"tile": {"tile_m": 2**31}}, TypeError, "does not fit a C int"),
        (
            {"tile": {"tile_m": 5000}},
            ValueError,
            "tile_m not divisible by warp_m * warp_tile_m",
        ),
        ({"tile": {"warp_m": 0}}, ZeroDivisionError, "integer modulo by zero"),
        ({"trait": {"pad_m": 1}}, TypeError, "trait.pad_m must be a bool"),
        ({"trait": {"pipeline": 1}}, TypeError, "trait.pipeline must be a str"),
        ({"trait": {"pipeline": "a\0b"}}, NotImplementedError, "C string cannot carry"),
        ({"trait": {"nope": 1}}, TypeError, "unexpected field in TraitSpec"),
        ({"batch_shape": "23"}, TypeError, "list or tuple of ints"),
        ({"batch_shape": [1 << 31]}, TypeError, "does not fit a C int"),
        ({"name": b"x"}, TypeError, "name must be a str"),
        ({"name": "a\0"}, NotImplementedError, "C string cannot carry"),
        (
            {"wave_size": 0},
            ValueError,
            "spec wave_size 0 != gfx950 wave_size 64",
        ),
        ({"block_size": -1}, ValueError, "block_size -1 != warp_m*warp_n*wave_size"),
        ({"nope": 1}, TypeError, "unexpected field in BatchedContractionSpec"),
        ({"tile": 1}, TypeError, "tile must be a dict"),
    ],
    ids=lambda v: str(v)[:40],
)
def test_the_direct_binding_contract_for_a_raw_dict(fields, exc, text):
    """The binding reads each value exactly (the router performs Python's own
    conversions first); anything else is refused, never quietly converted."""
    spec = _spec()
    d = batched_contraction_spec_to_dict(spec)
    for key, value in fields.items():
        if isinstance(value, dict) and isinstance(d.get(key), dict):
            d[key] = {**d[key], **value}
        else:
            d[key] = value
    with pytest.raises(exc, match=re.escape(text)):
        native.batched_contraction_serialize_ir(d, "gfx950")


def test_a_huge_batch_product_is_carried_not_refused():
    """A batch product past 2**62 is the builder's own business (the name and the
    count saturate); the binding carries every C int dim."""
    spec = _spec(batch_shape=(1 << 30, 1 << 30, 1 << 30))
    d = batched_contraction_spec_to_dict(spec)
    assert native.batched_contraction_kernel_name(d) == spec.kernel_name()
    assert native.batched_contraction_is_valid(d, "gfx950") == is_valid_spec(
        spec, "gfx950"
    )


def test_a_zero_warp_count_is_python_s_zero_division_not_a_crash():
    spec = _spec(tile=_tile(warp_m=0))
    expected = _python_error(lambda: build_batched_contraction(spec, "gfx950"))
    assert isinstance(expected, ZeroDivisionError)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch="gfx950", backend=mode)
            ),
            expected,
        )
    _same_error(
        _python_error(
            lambda: batched_contraction_is_valid(spec, "gfx950", backend="cpp")
        ),
        _python_error(lambda: is_valid_spec(spec, "gfx950")),
    )


def test_a_refusal_the_universal_twin_used_to_cut_short_carries_python_s_text():
    """dtl_prefetch without direct_to_lds and a direct_to_lds block_k that is not
    a multiple of the load width were silent NULL returns of the universal twin
    (an empty error); they carry Python's own ValueError text now."""
    for trait, tile in (
        (TraitSpec(dtl_prefetch=True), _tile()),
        (TraitSpec(direct_to_lds=True), _tile(tile_k=4, warp_tile_k=4)),
    ):
        spec = _spec(trait=trait, tile=tile)
        expected = _python_error(lambda: build_batched_contraction(spec, "gfx950"))
        assert isinstance(expected, ValueError)
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_batched_contraction(spec, arch="gfx950", backend=mode)
                ),
                expected,
            )


# ------------------------------------------------------------ the routing itself


def test_explicit_python_wins_over_the_environment(monkeypatch, engine_calls):
    spec, arch = _case(0)
    for env in ("cpp", "both", "python"):
        monkeypatch.setenv("ROCKE_BACKEND", env)
        before = len(engine_calls)
        r = lower_batched_contraction(spec, arch=arch, backend="python")
        assert r.backend == "python"
        assert len(engine_calls) == before


def test_environment_selects_the_twin(monkeypatch, engine_calls):
    spec, arch = _case(0)
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    r = lower_batched_contraction(spec, arch=arch)
    assert r.backend == "cpp" and engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    n = len(engine_calls)
    assert lower_batched_contraction(spec, arch=arch).backend == "python"
    assert len(engine_calls) == n


def test_both_raises_on_any_difference(monkeypatch):
    spec, arch = _case(0)
    real = native.batched_contraction_lower_llvm

    def wrong(d, a):
        return real(d, a) + "; extra\n"

    monkeypatch.setattr(native, "batched_contraction_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_batched_contraction(spec, arch=arch, backend="both")
    # and for the host-side entries
    monkeypatch.setattr(
        native, "batched_contraction_kernel_name", lambda d: "something else"
    )
    with pytest.raises(BackendMismatch):
        batched_contraction_kernel_name(spec, backend="both")


def test_missing_engine_fails_under_cpp(monkeypatch):
    """The cpp route never falls back to Python: a missing engine is an error."""
    spec, arch = _case(0)

    def missing(module="rocke_engine"):
        raise BackendError("the C++ engine extension 'rocke_engine' is not importable")

    monkeypatch.setattr(backend_mod, "import_engine", missing)
    for mode in ("cpp", "both"):
        with pytest.raises(BackendError):
            lower_batched_contraction(spec, arch=arch, backend=mode)
    with pytest.raises(BackendError):
        batched_contraction_kernel_name(spec, backend="cpp")
    # python never needs it
    assert (
        lower_batched_contraction(spec, arch=arch, backend="python").backend == "python"
    )


def test_the_engine_under_test_is_importable_and_named():
    assert importlib.import_module("rocke_engine") is native
    assert callable(native.batched_contraction_grid)


def test_native_args_for_a_strict_spec_are_the_spec_itself():
    spec = _spec()
    d, arch = batched_contraction_native_args(spec, "gfx950")
    assert d == batched_contraction_spec_to_dict(spec) and arch == "gfx950"


def _random_spec(rng):
    """A spec drawn from the values a tuner would try (mostly valid, some not):
    several fields at once, which the single-field matrix cannot reach."""
    atoms = [(32, 32, 16), (16, 16, 16), (32, 32, 8), (16, 16, 32), (16, 16, 8)]
    wtm, wtn, wtk = rng.choice(atoms)
    warp_m, warp_n = rng.choice([1, 2, 4]), rng.choice([1, 2, 4])
    tile = TileSpec(
        tile_m=warp_m * wtm * rng.choice([1, 2]),
        tile_n=warp_n * wtn * rng.choice([1, 2]),
        tile_k=wtk * rng.choice([1, 2, 4]),
        warp_m=warp_m,
        warp_n=warp_n,
        warp_k=rng.choice([1, 1, 1, 2]),
        warp_tile_m=wtm,
        warp_tile_n=wtn,
        warp_tile_k=wtk,
    )
    trait = TraitSpec(
        pipeline=rng.choice(["mem", "compv3", "compv4", "wsp3"]),
        scheduler=rng.choice(["intrawave", "interwave"]),
        epilogue=rng.choice(["default", "cshuffle"]),
        pad_m=rng.random() < 0.2,
        pad_n=rng.random() < 0.2,
        pad_k=rng.random() < 0.2,
        preshuffle_b=rng.random() < 0.1,
        direct_to_lds=rng.random() < 0.15,
        dtl_prefetch=rng.random() < 0.1,
        lds_swizzle=rng.random() < 0.15,
        cshuffle_no_alias=rng.random() < 0.15,
        chiplet_swizzle=rng.random() < 0.15,
        split_k=rng.choice([1, 1, 1, 2, 4]),
        lds_k_pad=rng.choice([0, 0, 4, 8, 16]),
        waves_per_eu=rng.choice([None, None, 1, 2]),
        emit_sched_hints=rng.choice([None, None, True, False]),
        ab_load_elem_bytes=rng.choice([None, None, 2]),
    )
    shape = tuple(rng.choice([1, 2, 3, 4]) for _ in range(rng.choice([0, 1, 2, 3])))
    return BatchedContractionSpec(
        tile=tile,
        batch_shape=shape,
        trait=trait,
        wave_size=rng.choice([64, 64, 64, 32]),
        name=rng.choice(["rocke_batched_contraction", "bc", "k" * 40]),
    )


def test_random_multi_field_specs_native_equals_python(engine_calls):
    """500 seeded specs, every (spec, arch): the routed cpp backend and the
    host-side entries give Python's outcome, success or refusal."""
    import random

    rng = random.Random(20261214)
    built = refused = 0
    for _ in range(500):
        spec = _random_spec(rng)
        arch = rng.choice(["gfx950", "gfx950", "gfx942"])
        py = _outcome(
            lambda: (
                serialize(build_batched_contraction(spec, arch)),
                lower_kernel_to_llvm(
                    build_batched_contraction(spec, arch), arch=arch, backend="python"
                ),
            )
        )
        got = _outcome(
            lambda: (
                lower_batched_contraction(
                    spec, arch=arch, backend="cpp", want_ir=True
                ).ir_text,
                lower_batched_contraction(spec, arch=arch, backend="cpp").llvm_text,
            )
        )
        assert got == py, (spec, arch, py, got)
        assert batched_contraction_is_valid(spec, arch, backend="cpp") == is_valid_spec(
            spec, arch
        )
        assert (
            batched_contraction_kernel_name(spec, backend="cpp") == spec.kernel_name()
        )
        built += py[0] == "ok"
        refused += py[0] == "err"
    assert built > 50 and refused > 50, (built, refused)


def test_wsp3_on_gfx942_is_python_s_refusal(engine_calls):
    """The wsp3 builder refuses gfx942 after the validity gate passed it: the
    universal twin used to return NULL with no error text for this."""
    spec = _spec(
        tile=_tile(warp_tile_m=16, warp_tile_n=16, warp_tile_k=16),
        trait=TraitSpec(pipeline="wsp3"),
    )
    assert is_valid_spec(spec, "gfx942") == (True, "ok")
    expected = _python_error(lambda: build_batched_contraction(spec, "gfx942"))
    assert isinstance(expected, ValueError) and "gfx950-only" in str(expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_contraction(spec, arch="gfx942", backend=mode)
            ),
            expected,
        )


_STRIDE_SHAPES = [
    (),
    [],
    (2, 3),
    [5],
    (2, 0),
    (2, -1),
    (0,),
    (_Int(2), _Int(3)),
    (2.0, 3.0),
    (True, 2),
    "23",
    b"\x02\x03",
    None,
    5,
    range(3),
    iter((2, 3)),
]
_STRIDE_INNERS = [
    0,
    7,
    -1,
    2**31 - 1,
    -(2**31),
    _Int(7),
    7.5,
    True,
    None,
    "7",
    2**40,
    1e30,
]


@pytest.mark.parametrize("shape", _STRIDE_SHAPES, ids=lambda v: repr(v)[:30])
def test_flatten_batch_strides_native_equals_python(shape, engine_calls):
    for inner in _STRIDE_INNERS:
        for mode in ("cpp", "both"):
            # an iterator is single-use: each call gets its own
            s1 = iter((2, 3)) if hasattr(shape, "__next__") else shape
            s2 = iter((2, 3)) if hasattr(shape, "__next__") else shape
            py = _outcome(lambda: flatten_batch_strides(s1, inner))
            got = _outcome(
                lambda: batched_contraction_flatten_batch_strides_routed(
                    s2, inner, backend=mode
                )
            )
            if got[0] == "err" and got[1] is NotImplementedError and py[0] == "ok":
                continue  # a value no C int / list of C ints stands for (documented)
            assert got == py, (shape, inner, mode, py, got)


def test_flatten_batch_strides_reaches_the_twin(engine_calls):
    assert batched_contraction_flatten_batch_strides_routed(
        (2, 3), 7, backend="cpp"
    ) == flatten_batch_strides((2, 3), 7)
    assert batched_contraction_flatten_batch_strides_routed(
        [2, 0], 7, backend="both"
    ) == flatten_batch_strides([2, 0], 7)
    assert len(engine_calls) >= 2
