# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the batched N-D contraction kernel.

:func:`lower_batched_contraction`, :func:`batched_contraction_kernel_name`,
:func:`batched_contraction_is_valid` and :func:`batched_contraction_grid_routed`
run one :class:`BatchedContractionSpec` through ``ROCKE_BACKEND`` (``python`` |
``cpp`` | ``both``, or an explicit ``backend=``, which wins over the
environment) the way the other families do (``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``batched_contraction.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.batched_contraction_*``
  (``platform/cpp/bindings/rocke_engine_batched_contraction.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays the plain
Python source the C++ twin mirrors.

Domain. The specs are plain dataclasses and nothing validates them at
construction, so Python builds specs the C struct cannot hold as they are: a
bool or a float where an int is meant, a truthy int for a flag, a non-str
pipeline, a name that is any object (it is only formatted), a batch shape that
is any iterable of numbers. The bridge keeps what Python does:

* a spec whose every field is in the twin's strict domain (an int that is not a
  bool and is a C int, a bool for each
  flag, a str a C string can carry, a list or tuple of such ints for the batch
  shape) goes to the engine as it is, and the twin's own validator and builder
  decide;
* any other spec first goes through Python's own checks, in Python's order, by
  running the Python builder (or validator, name, grid): whatever it raises is
  raised, unchanged. A spec Python accepts is then carried to the twin as the
  values the Python objects stand for (``int(v)``, ``bool(v)``, the text of a
  str-like), a field that cannot be carried being replaced by its default, and
  that carrying is PROVEN for the very spec at hand: the Python builder is run
  again on the carried spec and the two results (the lowered ``.ll`` or the
  serialized IR, the names, the validity verdicts, the grids) must be equal. A
  field the builder never reads (``chiplet_wgm`` with the swizzle off) can hold
  any object this way; a value that decides what Python emits, but that a C int
  or C string cannot hold (a float dimension that is part of the kernel name, an
  int that is not a C int, a NUL in a name), is a ``NotImplementedError``,
  never a quiet narrowing. A refusal verdict of ``is_valid_spec`` for such a spec
  is Python's own: its text can quote the very objects the C struct cannot hold.

An arch is strict when it is a plain str (its ``repr`` is the string in single
quotes, with no double quote); any other arch takes its refusal from Python,
which raises the unknown-target error with the text only Python's ``repr``
gives.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from decimal import Decimal
from numbers import Real
from typing import Any, Callable, Dict, List, Optional, Tuple

from .batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    flatten_batch_strides,
    is_valid_spec,
)
from .gemm_universal import TileSpec, TraitSpec

__all__ = [
    "batched_contraction_flatten_batch_strides_routed",
    "batched_contraction_grid_routed",
    "batched_contraction_is_valid",
    "batched_contraction_kernel_name",
    "batched_contraction_native_args",
    "batched_contraction_spec_to_dict",
    "lower_batched_contraction",
]

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

# Every numeric field is carried over the whole C int domain; the twin's own
# (guarded) arithmetic decides what it does with a value, exactly as Python does.
_C_INT = (INT32_MIN, INT32_MAX)
_DIM = _BLOCK = _TRAIT_INT = _ELEM = _MN = _C_INT

_TILE_INT_FIELDS = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_k",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
)
_TRAIT_STR_FIELDS = ("pipeline", "scheduler", "epilogue")
_TRAIT_BOOL_FIELDS = (
    "pad_m",
    "pad_n",
    "pad_k",
    "persistent",
    "chiplet_swizzle",
    "preshuffle_b",
    "direct_to_lds",
    "dtl_prefetch",
    "active_tile_skip",
    "tdm",
    "lds_swizzle",
    "cshuffle_no_alias",
    "split_barrier",
    "tdm_alternate_issuers",
    "tdm_early_refill",
)
_TRAIT_INT_FIELDS = (
    "chiplet_wgm",
    "chiplet_num_xcds",
    "chiplet_chunk_size",
    "dtl_cache_a",
    "dtl_cache_b",
    "lds_k_pad",
    "tdm_depth",
    "split_k",
)
_TRAIT_OPT_INT_FIELDS = ("waves_per_eu", "ab_load_elem_bytes")
_TRAIT_OPT_BOOL_FIELDS = ("emit_sched_hints",)


def _trait_range(field: str) -> Tuple[int, int]:
    return _ELEM if field == "ab_load_elem_bytes" else _TRAIT_INT


# ------------------------------------------------------------ strict domain


def carriable(text: str) -> bool:
    """Whether a C string can carry ``text``: no NUL, and a UTF-8 form."""
    if "\0" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def is_c_int(v: object) -> bool:
    """An ``int`` (subclass included) that is not a ``bool``, fits a C int and
    formats as its value (a subclass that formats differently changes the
    kernel name)."""
    return (
        isinstance(v, int)
        and not isinstance(v, bool)
        and INT32_MIN <= v <= INT32_MAX
        and format(v, "") == int.__repr__(v)
    )


def _plain_str(v: object) -> bool:
    """A str a C string carries whose formatting is its own text."""
    return (
        isinstance(v, str)
        and carriable(v)
        and format(v, "") == str.__str__(v)
        and repr(v) == str.__repr__(v)
    )


def _plain_arch(v: object) -> bool:
    """A plain str whose ``repr`` is the string in single quotes, so a refusal
    that quotes it needs no escaping."""
    return _plain_str(v) and repr(v) == "'" + str.__str__(v) + "'" and '"' not in v


def _is_exact_bool(v: object) -> bool:
    return isinstance(v, bool)


def _core_int(v: object, rng: Tuple[int, int]) -> bool:
    """A plain int (see :func:`is_c_int`) inside ``rng`` (a C int)."""
    return is_c_int(v) and rng[0] <= v <= rng[1]


def _wide_block(v: object) -> bool:
    """A plain int block_size of at most 38 digits: the engine carries one past a
    C int as its clamp plus its exact text and judges it exactly."""
    return type(v) is int and -(10**38) < v < 10**38


def _tile_is_strict(tile: object) -> bool:
    return type(tile) is TileSpec and all(
        _core_int(getattr(tile, k), _DIM) for k in _TILE_INT_FIELDS
    )


def _trait_is_strict(trait: object) -> bool:
    if type(trait) is not TraitSpec:
        return False
    if not all(_plain_str(getattr(trait, k)) for k in _TRAIT_STR_FIELDS):
        return False
    if not all(_is_exact_bool(getattr(trait, k)) for k in _TRAIT_BOOL_FIELDS):
        return False
    if not all(_core_int(getattr(trait, k), _TRAIT_INT) for k in _TRAIT_INT_FIELDS):
        return False
    for k in _TRAIT_OPT_INT_FIELDS:
        v = getattr(trait, k)
        if v is not None and not _core_int(v, _trait_range(k)):
            return False
    for k in _TRAIT_OPT_BOOL_FIELDS:
        v = getattr(trait, k)
        if v is not None and not _is_exact_bool(v):
            return False
    return True


def _strict(spec: object, arch: object) -> bool:
    """Whether every field is in the twin's strict domain."""
    if type(spec) is not BatchedContractionSpec:
        return False
    if not _plain_arch(arch):
        return False
    if not (_tile_is_strict(spec.tile) and _trait_is_strict(spec.trait)):
        return False
    if not (_core_int(spec.wave_size, _DIM) and _wide_block(spec.block_size)):
        return False
    if not _plain_str(spec.name):
        return False
    shape = spec.batch_shape
    return type(shape) in (tuple, list) and all(is_c_int(d) for d in shape)


def batched_contraction_spec_to_dict(spec: BatchedContractionSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    tile = {k: getattr(spec.tile, k) for k in _TILE_INT_FIELDS}
    trait = {
        k: getattr(spec.trait, k)
        for k in (
            _TRAIT_STR_FIELDS
            + _TRAIT_BOOL_FIELDS
            + _TRAIT_INT_FIELDS
            + _TRAIT_OPT_INT_FIELDS
            + _TRAIT_OPT_BOOL_FIELDS
        )
    }
    return {
        "tile": tile,
        "batch_shape": list(spec.batch_shape),
        "trait": trait,
        "wave_size": spec.wave_size,
        # An int block_size past a C int (explicit, or the derived product) is
        # sent as it is: the engine carries it as its clamp plus its exact text
        # (up to 38 digits) and its validity gate prints and compares the exact
        # value. Anything that is no int keeps the "derive" 0 (the spec's own
        # __post_init__ already made it an int for every spec Python builds).
        "block_size": spec.block_size if _wide_block(spec.block_size) else 0,
        "name": spec.name,
    }


# ------------------------------------------------------------- carrying


def _not_carried(what: str, value: object, why: str) -> NotImplementedError:
    return NotImplementedError(
        f"{what}={value!r} ({type(value).__name__}) is accepted by the Python "
        f"builder, but the C++ engine cannot carry it: {why}; use the python backend"
    )


def _to_c_int(what: str, v: object, rng: Tuple[int, int]) -> int:
    if not isinstance(v, (bool, int, Real, Decimal)):
        raise _not_carried(what, v, "the engine reads only a real number there")
    try:
        n = int(v)
    except (OverflowError, ValueError):
        raise _not_carried(what, v, "it has no integer value") from None
    if not rng[0] <= n <= rng[1]:
        raise _not_carried(
            what,
            v,
            f"its integer value {n} is outside [{rng[0]}, {rng[1]}], the range of a "
            "C int",
        )
    return n


def _to_c_str(what: str, v: object) -> str:
    text = v if isinstance(v, str) else format(v, "")
    if not isinstance(text, str) or not carriable(text):
        raise _not_carried(
            what, v, "its text is not a C string (a NUL or no UTF-8 form)"
        )
    return str.__str__(text)


_NO_DEFAULT = object()


def _default(cls, field: str) -> object:
    """The dataclass default of ``cls.field`` (``_NO_DEFAULT`` for a required
    field)."""
    for f in dataclasses.fields(cls):
        if f.name == field:
            if f.default is not dataclasses.MISSING:
                return f.default
            if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                return f.default_factory()  # type: ignore[misc]
    return _NO_DEFAULT


def _carried_spec(
    spec: BatchedContractionSpec,
) -> Tuple[BatchedContractionSpec, List[str]]:
    """``(carried spec, fields replaced by their default)``: the strict spec the
    Python objects of ``spec`` stand for. A field whose value cannot be carried
    is replaced by its default when it has one: whether that is harmless (the
    builder never reads the field) is for the caller's proof to decide, not
    assumed here."""
    replaced: List[str] = []

    def carry(what: str, fn: Callable[[], Any], default: object) -> Any:
        try:
            return fn()
        except NotImplementedError:
            if default is _NO_DEFAULT:
                raise
            replaced.append(what)
            return default

    tile = TileSpec(
        **{
            k: carry(
                f"tile.{k}",
                lambda k=k: _to_c_int(f"tile.{k}", getattr(spec.tile, k), _DIM),
                _default(TileSpec, k),
            )
            for k in _TILE_INT_FIELDS
        }
    )
    t: Dict[str, Any] = {}
    for k in _TRAIT_STR_FIELDS:
        t[k] = carry(
            f"trait.{k}",
            lambda k=k: _to_c_str(f"trait.{k}", getattr(spec.trait, k)),
            _default(TraitSpec, k),
        )
    for k in _TRAIT_BOOL_FIELDS:
        t[k] = carry(
            f"trait.{k}",
            lambda k=k: bool(getattr(spec.trait, k)),
            _default(TraitSpec, k),
        )
    for k in _TRAIT_INT_FIELDS:
        t[k] = carry(
            f"trait.{k}",
            lambda k=k: _to_c_int(f"trait.{k}", getattr(spec.trait, k), _TRAIT_INT),
            _default(TraitSpec, k),
        )
    for k in _TRAIT_OPT_INT_FIELDS:
        v = getattr(spec.trait, k)
        t[k] = (
            None
            if v is None
            else carry(
                f"trait.{k}",
                lambda k=k, v=v: _to_c_int(f"trait.{k}", v, _trait_range(k)),
                _default(TraitSpec, k),
            )
        )
    for k in _TRAIT_OPT_BOOL_FIELDS:
        v = getattr(spec.trait, k)
        t[k] = None if v is None else bool(v)
    if isinstance(spec.batch_shape, Iterator):
        raise _not_carried(
            "batch_shape",
            spec.batch_shape,
            "a single-use iterator has no stable value (Python's own calls consume it)",
        )
    shape = tuple(
        _to_c_int(f"batch_shape[{i}]", d, _C_INT)
        for i, d in enumerate(spec.batch_shape)
    )
    carried = BatchedContractionSpec(
        tile=tile,
        batch_shape=shape,
        trait=TraitSpec(**t),
        wave_size=carry(
            "wave_size",
            lambda: _to_c_int("wave_size", spec.wave_size, _DIM),
            _default(BatchedContractionSpec, "wave_size"),
        ),
        block_size=carry(
            "block_size",
            lambda: (
                spec.block_size
                if _wide_block(spec.block_size)
                else _to_c_int("block_size", spec.block_size, _BLOCK)
            ),
            _default(BatchedContractionSpec, "block_size"),
        ),
        name=carry(
            "name",
            lambda: _to_c_str("name", spec.name),
            _default(BatchedContractionSpec, "name"),
        ),
    )
    return carried, replaced


def _carried_arch(arch: object) -> str:
    """The arch Python resolved a known target from, as the plain str the
    engine reads (the text of an object that stands for one; the caller's proof
    shows Python gives the same result for it). A refused arch never reaches
    here: Python raises for it."""
    try:
        text = str.__str__(arch) if isinstance(arch, str) else format(arch, "")
    except Exception:  # noqa: BLE001
        text = None
    if isinstance(text, str):
        text = str.__str__(text)
    if not isinstance(text, str) or not _plain_arch(text):
        raise _not_carried("arch", arch, "the engine reads only a plain str there")
    return text


def _no_carry(what: str, replaced: List[str]) -> NotImplementedError:
    note = (
        f" (fields without a C form, replaced by their default: {', '.join(replaced)})"
        if replaced
        else ""
    )
    return NotImplementedError(
        f"the {what} of this spec differs once its fields are carried as plain "
        f"ints, bools and strs{note}: it holds values that only Python's own "
        "objects express (e.g. a float or bool dimension that is part of the "
        "kernel name, or a field the builder reads that no C value can stand "
        "for); the C++ engine cannot carry them; use the python backend"
    )


def _carry_proven(
    spec: BatchedContractionSpec,
    arch: object,
    py_value: object,
    value_of: Callable[[BatchedContractionSpec, str], object],
    what: str,
) -> Tuple[dict, str]:
    """The carried ``(dict, arch)`` of a spec outside the strict domain that
    Python accepted, with the proof that ``value_of`` (the entry's Python
    counterpart) is unchanged: ``value_of(carried) == py_value``, where
    ``py_value`` is its result for ``spec``, already computed."""
    carried_arch = _carried_arch(arch)
    carried, replaced = _carried_spec(spec)
    try:
        same = repr(value_of(carried, carried_arch)) == repr(py_value)
    except Exception:  # noqa: BLE001 - the carried spec is not the one Python accepted
        same = False
    if not same:
        raise _no_carry(what, replaced)
    return batched_contraction_spec_to_dict(carried), carried_arch


def batched_contraction_native_args(
    spec: BatchedContractionSpec,
    arch: object,
    *,
    entry: str = "serialize_ir",
    with_ir: bool = False,
) -> Tuple[dict, object]:
    """``(spec dict, arch)`` for the ``rocke_engine.batched_contraction_<entry>``
    build entries (``lower_llvm``, ``serialize_ir``, ``verify``), such that the
    engine's outcome is Python's.

    A spec outside the strict domain is first run through the Python builder:
    whatever Python raises for it is raised here, in Python's order (the build,
    then what the entry's own Python counterpart raises: the lowerer, the
    serializer or the verifier; with ``with_ir`` the lowerer's caller also
    serializes). A spec Python builds is carried as the plain values it stands
    for, once the Python builder has proven that the carried spec gives the same
    text the entry returns (``NotImplementedError`` otherwise, and for a value a
    C int / C string cannot carry)."""
    if _strict(spec, arch):
        return batched_contraction_spec_to_dict(spec), arch
    from ...core.backend import BACKEND_PYTHON
    from ...core.ir_serialize import serialize
    from ...core.lower_llvm import lower_kernel_to_llvm
    from ...core.verify import verify

    def text(s: BatchedContractionSpec, arch_: str):
        k = build_batched_contraction(s, arch_)
        if entry == "lower_llvm":
            out = lower_kernel_to_llvm(k, arch=arch_, backend=BACKEND_PYTHON)
            return (out, serialize(k)) if with_ir else out
        if entry == "serialize_ir":
            return serialize(k)
        return [str(d) for d in verify(k)]

    py_value = text(spec, arch)  # Python's own checks and the entry's counterpart
    d, a = _carry_proven(spec, arch, py_value, text, f"{entry} result")
    return d, a


def lower_batched_contraction(
    spec: BatchedContractionSpec,
    *,
    arch: str = "gfx950",
    backend: Optional[str] = None,
    want_ir: bool = False,
):
    """Lower a :class:`BatchedContractionSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_batched_contraction(spec, arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        args = batched_contraction_native_args(
            spec, arch, entry=entry, with_ir=want_ir and entry == "lower_llvm"
        )
        engine = import_engine()
        return getattr(engine, f"batched_contraction_{entry}")(*args)

    return lower_family(
        family="batched_contraction",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )


# ------------------------------------------- the host-side entries, routed


def _routed(
    what: str,
    backend: Optional[str],
    py_fn: Callable[[], Any],
    cpp_fn: Callable[[], Any],
    spec_name: str,
    arch: object,
):
    """The python / cpp / both driver of an entry that returns a value."""
    from ...core.backend import (
        BACKEND_BOTH,
        BACKEND_CPP,
        BackendMismatch,
        resolve_backend,
    )

    chosen = resolve_backend(backend)
    if chosen == BACKEND_CPP:
        return cpp_fn()
    py = py_fn()
    if chosen != BACKEND_BOTH:
        return py
    cpp = cpp_fn()
    if repr(py) != repr(cpp):
        raise BackendMismatch(
            f"python vs cpp engine disagree for batched_contraction {what} "
            f"'{spec_name}' on {arch}: python {py!r} vs cpp {cpp!r}"
        )
    return py


def batched_contraction_is_valid(
    spec: BatchedContractionSpec,
    arch: str = "gfx950",
    *,
    backend: Optional[str] = None,
) -> Tuple[bool, str]:
    """``is_valid_spec(spec, arch)`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp() -> Tuple[bool, str]:
        if not _plain_arch(arch):
            # The refusal of an arch quotes it with Python's repr (the unknown
            # target error, nested in the reason): only Python's own text is it.
            return is_valid_spec(spec, arch)
        if _strict(spec, arch):
            args: Tuple[dict, object] = (batched_contraction_spec_to_dict(spec), arch)
        else:
            verdict = is_valid_spec(spec, arch)  # Python's own checks first
            if not verdict[0]:
                # A refusal of a spec outside the strict domain is Python's own
                # verdict: its text can quote the very objects the C struct
                # cannot hold, and carrying them would give the verdict of a
                # different spec.
                return verdict
            args = _carry_proven(spec, arch, verdict, is_valid_spec, "validity verdict")
        ok, why = import_engine().batched_contraction_is_valid(*args)
        return bool(ok), why

    return _routed(
        "is_valid_spec",
        backend,
        lambda: is_valid_spec(spec, arch),
        cpp,
        name_of(spec),
        arch,
    )


def batched_contraction_kernel_name(
    spec: BatchedContractionSpec, *, backend: Optional[str] = None
) -> str:
    """``BatchedContractionSpec.kernel_name()`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp() -> str:
        if _strict(spec, "gfx950"):
            d = batched_contraction_spec_to_dict(spec)
        else:
            d, _ = _carry_proven(
                spec,
                "gfx950",
                spec.kernel_name(),
                lambda s, _arch: s.kernel_name(),
                "kernel name",
            )
        return import_engine().batched_contraction_kernel_name(d)

    return _routed("kernel_name", backend, spec.kernel_name, cpp, name_of(spec), "-")


def batched_contraction_grid_routed(
    spec: BatchedContractionSpec,
    m: int,
    n: int,
    *,
    backend: Optional[str] = None,
):
    """``batched_contraction_grid(spec, m, n)`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp():
        if _strict(spec, "gfx950") and _core_int(m, _MN) and _core_int(n, _MN):
            d = batched_contraction_spec_to_dict(spec)
            mm, nn = m, n
        else:
            py = batched_contraction_grid(spec, m, n)
            mm = _to_c_int("m", m, _MN)
            nn = _to_c_int("n", n, _MN)
            d, _ = _carry_proven(
                spec,
                "gfx950",
                py,
                lambda s, _arch: batched_contraction_grid(s, mm, nn),
                "launch grid",
            )
        try:
            return tuple(import_engine().batched_contraction_grid(d, mm, nn))
        except ValueError as e:
            if "does not fit in C int" not in str(e):
                raise
            raise NotImplementedError(
                "the launch grid of this spec has a z extent (the flattened batch "
                f"count) outside a C int, which the engine's int[3] cannot carry: {e}; "
                "use the python backend"
            ) from None

    return _routed(
        "grid",
        backend,
        lambda: batched_contraction_grid(spec, m, n),
        cpp,
        name_of(spec),
        "-",
    )


def batched_contraction_flatten_batch_strides_routed(
    batch_shape,
    inner_size,
    *,
    backend: Optional[str] = None,
) -> int:
    """``flatten_batch_strides(batch_shape, inner_size)`` through
    ``ROCKE_BACKEND``. A list / tuple of C ints and a C int go to the twin as
    they are; anything else is Python's own call first (its exact exception), then
    carried as ints, once Python gives the same number for them."""
    from ...core.backend import import_engine

    def cpp() -> int:
        if (
            type(batch_shape) in (tuple, list)
            and all(is_c_int(d) for d in batch_shape)
            and is_c_int(inner_size)
        ):
            dims, inner = list(batch_shape), inner_size
        else:
            py = flatten_batch_strides(batch_shape, inner_size)  # Python's own checks
            if isinstance(batch_shape, Iterator):
                raise _not_carried(
                    "batch_shape",
                    batch_shape,
                    "a single-use iterator has no stable value (Python's own calls "
                    "consume it)",
                )
            # Python tests ``not batch_shape`` first and never iterates a falsy
            # shape (None, 0, "" ...): it stands for no dims.
            dims = (
                []
                if not batch_shape
                else [
                    _to_c_int(f"batch_shape[{i}]", d, _C_INT)
                    for i, d in enumerate(batch_shape)
                ]
            )
            inner = _to_c_int("inner_size", inner_size, _C_INT)
            try:
                same = repr(flatten_batch_strides(tuple(dims), inner)) == repr(py)
            except Exception:  # noqa: BLE001
                same = False
            if not same:
                raise _no_carry("stride", [])
        return import_engine().batched_contraction_flatten_batch_strides(dims, inner)

    return _routed(
        "flatten_batch_strides",
        backend,
        lambda: flatten_batch_strides(batch_shape, inner_size),
        cpp,
        "-",
        "-",
    )
