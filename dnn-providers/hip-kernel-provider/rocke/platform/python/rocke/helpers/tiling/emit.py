# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""IR-emitting tiling verbs -- the author surface's lowering layer.

This module is EVERYTHING that threads the IRBuilder (``b``) -- the lowering vessel. It drives
ALL addressing from rocke.helpers.tiling's own :class:`~rocke.helpers.tiling.encoding.WarpDistributionEncoding`
via an IR-emitting ``calculate_x`` (:func:`emit_tensor_coordinates`), then reads/writes memory
through the :class:`~rocke.helpers.tiling.descriptors.TensorWindow` (memory side) into a
:class:`~rocke.helpers.tiling.fragments.Fragment` (register side). It bottoms out ONLY at raw IRBuilder
ops (``global_load`` / ``global_store`` / integer arithmetic) -- it does **not** use rocke's
``mfma_gemm_inner`` loaders/k-loop/epilogue. This is the isolated new-API surface.

``b`` is the only rocke dependency here (the IRBuilder + a couple of element types). Everything
about *where each element lives* comes from our encodings; the pure value objects live in
:mod:`rocke.helpers.tiling.descriptors` and :mod:`rocke.helpers.tiling.fragments`.

Which bound checks a global access needs is decided once, by the shared rule in
:mod:`rocke.helpers.tiling.clipping` (the same decision ``explain_bounds_checks`` reports). A window
proven inside its tensor with int strides is addressed here by one i32 element index; every other
global access is handed, one split coordinate per tensor axis, to
:mod:`rocke.helpers.tiling.safe_access`, which places its address and masks it by its validity.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from ...core.dtypes import dtype_info
from ...core.ir import I8, Type, Value, VectorType, fits_i32
from ...core.storage import (
    elements_to_storage,
    is_register_packed,
    offset_to_storage,
    storage_group,
    storage_to_elements,
)
from ..mma_io import storage_element_type, storage_vector_type
from .analysis.vectorization import widest_vector_units
from .clipping import (
    GlobalForm,
    check_tile_rank,
    contiguous_run,
    global_store_width,
    is_lds,
    leading_rank,
    plan_window,
    register_run,
    storage_unit_bytes,
    widest_word_group,
)
from .descriptors import TensorDesc, TensorWindow
from .encoding import WarpDistributionEncoding, lane_terms, register_coord_offsets
from .fragments import Fragment, TileDesc, storage_slots
from .register_moves import move_registers_into
from .safe_access import access_alignment, load_accesses, store_accesses
from .tensor_transforms.ranges import AffineCoord, Congruence, Interval

__all__ = [
    "emit_tensor_coordinates",
    "fill_fragment",
    "lds_access_units",
    "lds_allocation",
    "lds_element_span",
    "load_fragment",
    "planned_global_access_units",
    "store_fragment",
]


def _refuse_nonzero_pad(verb: str, pad: Any) -> None:
    """Refuse a ``pad`` other than 0: an element outside the tensor loads as 0 and no other fill
    is implemented, so a non-zero ``pad`` would be ignored. An IR value is no pad at all.
    """
    if isinstance(pad, Value):
        raise TypeError(
            f"{verb}: pad is the IR value {pad.name} -- pad is a Python number, and only pad=0 "
            "is implemented; leave pad at its default"
        )
    if pad != 0:
        raise NotImplementedError(
            f"{verb}: pad={pad!r} -- only pad=0 is implemented (an element outside the tensor "
            "loads as 0); leave pad at its default"
        )


def _refuse_coherency(verb: str, coherency: Any) -> None:
    """Refuse a ``coherency`` other than 0: no cache-coherency control is implemented, so any
    other value would be ignored. An IR value is no coherency at all."""
    if isinstance(coherency, Value):
        raise TypeError(
            f"{verb}: coherency is the IR value {coherency.name} -- coherency is a Python int, and "
            "only its default 0 is implemented; leave coherency at its default"
        )
    if coherency != 0:
        raise NotImplementedError(
            f"{verb}: coherency={coherency!r} -- no cache-coherency control is implemented; every "
            "access uses the default cache behaviour, so leave coherency at its default (0)"
        )


def _unit_index(b: Any, element_index: Any, dtype: Any) -> Any:
    """Convert a flat element index into the storage-unit index an access is addressed by,
    ``element_index * bits / unit_bits``. Emits nothing when one element is one unit (every
    byte-or-wider dtype), so their IR is unchanged. A packed index is divided by the elements of one
    whole-word group (:func:`rocke.core.storage.storage_group`) before it is multiplied
    by that group's words, ``(element_index / 16) * 3`` for a 6-bit dtype: exact, because every
    packed access starts on a whole word and so on a whole group
    (:func:`~rocke.helpers.tiling.clipping.contiguous_run`), and it never overflows i32 where the
    element index does not, as multiplying first would past a third of the i32 range for a 6-bit
    dtype."""
    registers, slots = storage_group(dtype.name)
    if registers == 1:
        return element_index
    groups = b.div(element_index, b.const_i32(registers))
    return groups if slots == 1 else b.mul(groups, b.const_i32(slots))


def _cast_element(b: Any, value: Any, src: Any, dst: Any) -> Any:
    """Honest, fail-fast element cast: identity, or the proven f32->{f16,bf16} accumulator
    narrowing. Any other conversion raises rather than silently doing the wrong thing.
    """
    if src.name == dst.name:
        return value
    if src.name == "f32":
        return b.cast_f32_to(value, dst)  # validates the target itself
    raise NotImplementedError(
        f"unsupported fragment cast on store -- src={src.name!r}, dst={dst.name!r}, "
        f"expected src==dst or src=='f32'"
    )


def emit_lane_contributors(
    b: Any, encoding: WarpDistributionEncoding, thread: Any
) -> dict[tuple[int, int], Any]:
    """The thread-only partition decomposition, factored out of :func:`emit_tensor_coordinates` so a
    per-register loop can emit it ONCE. It depends on ``thread`` alone (never the register index), so
    hoisting it keeps each store/load address ``base + <compile-time constant>`` -- which the LLVM
    LoadStoreVectorizer needs to see to merge consecutive scalar stores into a wide ``dwordx4``:
    re-deriving the lane ``mod``/``div`` per register instead makes each address a structurally
    distinct expression the vectorizer cannot relate.
    Decomposes across ALL partition buckets, wave partition outer -> lane inner (last fastest):
    ``thread % wave_size`` falls out as the lane, ``thread // wave_size`` as the wave.
    """
    contributor: dict[tuple[int, int], Any] = {}
    partition_buckets: list[tuple[int, int]] = []
    for majors, minors in zip(encoding.lane_to_rh_major, encoding.lane_to_rh_minor):
        partition_buckets.extend(zip(majors, minors))
    suffix = 1
    for position in reversed(range(len(partition_buckets))):
        length = encoding.bucket_length(*partition_buckets[position])
        if length == 1:
            contributor[partition_buckets[position]] = b.const_i32(0)
        else:
            divided = thread if suffix == 1 else b.div(thread, b.const_i32(suffix))
            contributor[partition_buckets[position]] = b.mod(
                divided, b.const_i32(length)
            )
        suffix *= length
    return contributor


def emit_coordinates_for_register(
    b: Any,
    encoding: WarpDistributionEncoding,
    lane_contributors: dict[tuple[int, int], Any],
    register_index: int,
) -> tuple[Any, ...]:
    """Place the compile-time ``register_index`` and reconstruct each X coordinate innermost-stride-1,
    reusing the hoisted ``lane_contributors`` (:func:`emit_lane_contributors`). The lane terms are
    SHARED SSA across registers; only the register terms (compile-time constants) vary -- so
    consecutive registers' coordinates, and thus addresses, differ by a constant. Returns ONE SSA
    coordinate per X-dim (2 for an MMA fragment, N for a data tile).
    """
    register_buckets = list(
        zip(encoding.register_to_rh_major, encoding.register_to_rh_minor)
    )
    register_lengths = [encoding.bucket_length(*bucket) for bucket in register_buckets]

    contributor = dict(lane_contributors)  # copy -- never mutate the hoisted lane map
    remainder = register_index
    register_values = [0] * len(register_lengths)
    for position in reversed(range(len(register_lengths))):
        register_values[position] = remainder % register_lengths[position]
        remainder //= register_lengths[position]
    for bucket, value in zip(register_buckets, register_values):
        contributor[bucket] = b.const_i32(value)

    coordinates: list[Any] = []
    for x_dim, levels in enumerate(encoding.hierarchical_lengths):
        coordinate: Any | None = None
        stride = 1
        for level in reversed(range(len(levels))):
            source = contributor.get((x_dim + 1, level))
            if source is not None:
                term = source if stride == 1 else b.mul(source, b.const_i32(stride))
                coordinate = term if coordinate is None else b.add(coordinate, term)
            stride *= levels[level]
        coordinates.append(coordinate if coordinate is not None else b.const_i32(0))
    return tuple(coordinates)


def emit_tensor_coordinates(
    b: Any, encoding: WarpDistributionEncoding, thread: Any, register_index: int
) -> tuple[Any, ...]:
    """IR-emitting ``calculate_x``: (runtime ``thread`` id SSA, compile-time register) -> coords.

    Thin composition of :func:`emit_lane_contributors` (the thread-only decomposition) + a single
    :func:`emit_coordinates_for_register`. A loop over registers should instead call
    ``emit_lane_contributors`` ONCE and ``emit_coordinates_for_register`` per register, so the lane
    ``mod``/``div`` is emitted once and the addresses stay ``base + <constant>`` (which the store
    vectorizer needs to widen a strided global store). Single-wave (NDimP=1) and block-wide ``wave_dist``
    (NDimP=2) are the same code, driven by ``thread`` alone. Returns ONE SSA coordinate per X-dim.
    """
    return emit_coordinates_for_register(
        b, encoding, emit_lane_contributors(b, encoding, thread), register_index
    )


def fill_fragment(b: Any, fragment: Fragment, scalar: Any) -> None:
    """Set every register of `fragment` to `scalar`, element-wise (no layout, no addressing). A zero
    fill is the zero of the fragment's storage type, so a tf32 or packed fragment is all-zero words.

    Only a compile-time zero fill is implemented today. A nonzero or runtime `scalar` is REJECTED
    rather than silently zero-filled, so a caller asking for ones gets a loud failure instead of a
    wrong fragment.
    """
    if not (isinstance(scalar, int) and scalar == 0):
        raise NotImplementedError(
            f"fill_fragment supports only a compile-time zero fill -- got scalar={scalar!r}; "
            "nonzero/runtime scalar splat is not implemented"
        )
    storage = fragment.storage_type
    fragment.value = b.zero_vec(storage.elem, storage.count)


def _as_value(b: Any, x: Any) -> Any:
    """An int becomes a const_i32; an SSA value passes through unchanged."""
    return b.const_i32(x) if isinstance(x, int) else x


def _scaled(b: Any, position: Any, stride: Any) -> Any:
    """``position * stride`` as IR: an int stride 1 adds nothing, another int stride is a
    constant, a runtime stride is its Value."""
    if isinstance(stride, Value):
        return b.mul(position, stride)
    return position if stride == 1 else b.mul(position, b.const_i32(stride))


def _positions(b: Any, window: TensorWindow, coords: tuple[Any, ...]) -> list[Any]:
    """Per-tile-axis position = origin + coord (the basis of the one-index address).
    Tile axis ``i`` lies on tensor axis ``leading_rank + i``, so it takes that axis's origin.
    """
    lead = leading_rank(window, len(coords))
    return [
        b.add(_as_value(b, window.origin[lead + axis]), coord)
        for axis, coord in enumerate(coords)
    ]


def _address(
    b: Any,
    window: TensorWindow,
    positions: list[Any],
    leading_positions: list[Any] | None = None,
) -> Any:
    """The strided element index from the tile axes' precomputed positions: ``sum(position *
    stride)`` over the tile axes in axis order, then ``position * stride`` of each leading axis in
    axis order. A leading axis's position is its origin (the tile covers one index of it) unless
    ``leading_positions`` gives it (a swizzle may move it, see :func:`_lds_index`).
    """
    lead = leading_rank(window, len(positions))
    if leading_positions is None:
        leading_positions = [_as_value(b, window.origin[axis]) for axis in range(lead)]
    strides = window.tensor.strides
    address: Any = None
    for axis, position in enumerate(positions):
        term = _scaled(b, position, strides[lead + axis])
        address = term if address is None else b.add(address, term)
    for axis, position in enumerate(leading_positions):
        term = _scaled(b, position, strides[axis])
        address = term if address is None else b.add(address, term)
    return address


def _refuse_proven_overlap(tensor: TensorDesc) -> None:
    """Refuse a store through ``tensor`` when two of its positions provably reach one element.
    A view proven not to alias, or one the proofs cannot decide, passes."""
    if tensor._strides_injective():
        return
    overlap = tensor._aliasing_positions()
    if overlap is None:
        return
    first, second = overlap
    raise ValueError(
        f"store_fragment: positions {first} and {second} of the tensor reach the same element "
        "-- a store through an aliasing view races; store through a view whose positions are "
        "all different elements"
    )


def _check_lds_buffer(
    verb: str,
    buffer: Any,
    tensor: TensorDesc,
    lds_swizzle: bool | Callable[[Any, list], list],
) -> None:
    """Fail fast unless ``buffer`` can hold ``tensor``: an LDS buffer is flat (rank 1) and is at least
    the :func:`lds_allocation` for the tensor -- its storage element, and room for the descriptor's
    span (or the built-in swizzle's reach). The descriptor is the one home of the buffer's layout;
    the allocation only gives it room, so a buffer that disagrees with it is refused here rather
    than read or written out of range (LDS accesses are unclipped). Window origins are trusted, as
    for every LDS access. A packed tensor is addressed in whole words, which no swizzle keeps
    together, so a swizzle is refused for it.
    """
    buffer_type = buffer.type
    dtype = tensor.dtype
    element, units = lds_allocation(tensor, lds_swizzle)
    if is_register_packed(dtype.name) and lds_swizzle:
        raise NotImplementedError(
            f"{verb}: an LDS swizzle of packed {dtype.name} data -- a swizzle moves elements, and "
            f"{dtype.name} elements are addressed in whole 32-bit words -- TODO: not implemented yet"
        )
    if len(buffer_type.shape) != 1:
        raise ValueError(
            f"{verb}: the LDS buffer {buffer_type.name} has rank {len(buffer_type.shape)} -- an LDS "
            f"buffer is flat; its layout lives in the tensor descriptor. Allocate it with "
            f"lds_allocation: smem_alloc({element.name}, [{units}])"
        )
    if buffer_type.elem.name != element.name:
        raise ValueError(
            f"{verb}: LDS buffer element {buffer_type.elem.name}, expected {element.name} (the "
            f"storage element of {dtype.name} data) -- allocate the buffer with lds_allocation"
        )
    if units > buffer_type.shape[0]:
        span = lds_element_span(tensor, lds_swizzle)
        held = "" if units == span else f", held in {units} {element.name} elements"
        raise ValueError(
            f"{verb}: the LDS tensor spans {span} {dtype.name} elements{held}, but the buffer "
            f"holds {buffer_type.shape[0]} -- size the allocation with lds_allocation"
        )


def _lane_base_index(
    b: Any, window: TensorWindow, tile_desc: TileDesc, thread: Any
) -> tuple[list[Any], Any]:
    """Register 0's positions and element index -- the lane-only part of every register's address,
    emitted ONCE per access. Returns ``(positions, index)``: the positions feed the per-register
    positions of the bank-conflict address map and the index feeds :func:`_register_index`.
    """
    coords = emit_coordinates_for_register(
        b, tile_desc.layout, emit_lane_contributors(b, tile_desc.layout, thread), 0
    )
    positions = _positions(b, window, coords)
    return positions, _address(b, window, positions)


def _register_positions(
    b: Any, tile_desc: TileDesc, base_positions: list[Any], register: int
) -> list[Any]:
    """The register's per-axis positions: the lane base positions plus the register's compile-time
    coordinate offset on each axis (an axis with no offset reuses the base value)."""
    deltas = register_coord_offsets(tile_desc.layout, register)
    return [
        position if delta == 0 else b.add(position, b.const_i32(delta))
        for position, delta in zip(base_positions, deltas, strict=True)
    ]


def _register_index(
    b: Any,
    window: TensorWindow,
    tile_desc: TileDesc,
    thread: Any,
    base_index: Any,
    register: int,
    dtype: Any,
) -> Any:
    """The register's storage-unit index: the lane base index (already in storage units, see
    :func:`_unit_index`) plus the register's compile-time coordinate offset linearized by the tensor
    strides and converted to units (:func:`rocke.core.storage.offset_to_storage`). Consecutive
    registers' indices then differ by a constant, which the backend vectorizer can merge; it is
    bit-exact with :func:`_address` of the register's positions by linearity. The offset keeps its
    sign: a negative stride (a reversed view) gives a negative offset. The strides are ints: the
    one-i32-index form and LDS, this index's users, take no runtime stride.

    The base and the register's index both fit the i32 address arithmetic, but the distance
    between them need not: with large strides, two registers of one tile can lie further apart
    than an i32 constant reaches (base ``-2**31``, register ``0``). Such a register's index is
    computed from its own positions instead (:func:`_address`), as a wide load addresses its run.
    """
    deltas = register_coord_offsets(tile_desc.layout, register)
    lead = leading_rank(window, len(deltas))
    offset = offset_to_storage(
        dtype.name,
        sum(
            delta * window.tensor.strides[lead + axis]
            for axis, delta in enumerate(deltas)
        ),
    )
    if offset == 0:
        return base_index
    if not fits_i32(offset):
        coords = emit_tensor_coordinates(b, tile_desc.layout, thread, register)
        return _unit_index(b, _address(b, window, _positions(b, window, coords)), dtype)
    return b.add(base_index, b.const_i32(offset))


def _check_packed_runs_aligned_applies(
    verb: str, window: TensorWindow, packed_runs_aligned: bool
) -> None:
    """Refuse ``packed_runs_aligned=True`` for a window whose dtype is not packed: the statement is
    about whole 32-bit words of a sub-byte dtype, and any other dtype's runtime origins and lengths
    are masked or trusted per element, so the flag would be read by nothing."""
    dtype = window.tensor.dtype
    if packed_runs_aligned and not is_register_packed(dtype.name):
        raise ValueError(
            f"{verb} failed - packed_runs_aligned=True with {dtype.name}, expected a packed "
            f"sub-byte dtype (fp4, fp6, i4); {dtype.name} runtime origins and lengths need no "
            "statement, so drop the argument"
        )


def planned_global_access_units(tile_desc: TileDesc, window: TensorWindow) -> int:
    """Storage units one global access of a lane's run of `window` should reach: the widest vector
    of at most 16 bytes that divides the innermost stride-1 register run
    (:func:`~rocke.helpers.tiling.clipping.register_run`), else 1. A packed sub-byte dtype's run is
    counted in 32-bit words, in whole-word groups.

    It is a fact of the layout, not of how a verb emits the access: :func:`load_fragment` moves
    the run in one wide load where the width rule allows
    (:func:`~rocke.helpers.tiling.clipping.contiguous_run`: a storage unit it moves wide, every
    other stride a multiple of the width; a checked access of packed data moves one whole-word
    group), and :func:`store_fragment` on the one-32-bit-index form stores one storage unit per
    access, addressed as the lane base index plus a compile-time constant so the backend can merge
    the run to this width. Unlike ``contiguous_run``, the other strides do not narrow it: a run
    that starts unaligned is still contiguous, and a global access needs no alignment.
    """
    run = register_run(tile_desc, window)
    if run is None:
        return 1
    dtype = window.tensor.dtype
    if is_register_packed(dtype.name):
        return widest_word_group(
            elements_to_storage(dtype.name, run[1]), storage_group(dtype.name)[1]
        )
    return widest_vector_units(run[1], storage_unit_bytes(dtype) * 8)


# The built-in swizzle (``lds_swizzle=True``) XORs block bits [3:6) of the last position: it moves
# blocks of 8 elements, 8 blocks per 64-element group, and never splits a block.
_SWIZZLE_BLOCK_BITS = 3
_SWIZZLE_BLOCK = 1 << _SWIZZLE_BLOCK_BITS
_SWIZZLE_BLOCKS = 8
_SWIZZLE_GROUP = _SWIZZLE_BLOCK * _SWIZZLE_BLOCKS


def _swizzle_lds_positions(b: Any, positions: list) -> list:
    """XOR-swizzle the last LDS position by the one before it, at b128-block (8-f16) granularity:
    ``m -> ((m>>3) ^ (outer & 7)) << 3 | (m & 7)``. Keeps every 8-f16 (b128) run contiguous while
    de-aliasing LDS banks across the outer (K) dim -> conflict-free WITHOUT padding (which breaks
    alignment). A bijection of the physical ``(outer, m)``, so applying it identically to the store and
    the read leaves correctness intact regardless of the two fragments' layouts. Requires each access to
    be naturally vw-aligned within an 8-f16 block (true for our b128 store / b64 read), and the last
    axis to be the buffer's stride-1 axis (checked by :func:`_check_builtin_swizzle`): the swizzled
    positions are then linearised by the descriptor strides like any other LDS position.
    """
    if len(positions) < 2:
        return positions
    outer, m = positions[-2], positions[-1]
    # m ^ ((outer & 7) << 3): flips m's block bits [3:6] by (K&7), leaving the low-3 (8-f16 b128 run)
    # intact -> identical bank mapping to a block XOR, in 3 VALU ops (mod, shl, xor) not 6.
    m_swz = b.xor(
        m,
        b.shl(
            b.mod(outer, b.const_i32(_SWIZZLE_BLOCKS)),
            b.const_i32(_SWIZZLE_BLOCK_BITS),
        ),
    )
    return positions[:-1] + [m_swz]


def _swizzled_row_length(tensor: TensorDesc) -> int:
    """How far a row of the last axis reaches under the built-in swizzle: its length rounded up to
    the swizzle's 64-element group. A row of 48 f16 reaches element 63 of its group::

        position (outer = 7)   0..7    8..15   ...  40..47
        swizzled               56..63  48..55  ...  16..23     <- 56..63 lies past the 48
    """
    tensor._require_static_for_lds("the built-in LDS swizzle")
    length = tensor.lengths[-1]
    return -(-length // _SWIZZLE_GROUP) * _SWIZZLE_GROUP


def lds_element_span(
    tensor: TensorDesc, lds_swizzle: bool | Callable[[Any, list], list] = False
) -> int:
    """The elements of ``tensor``'s dtype an LDS buffer for it must reach, with the ``lds_swizzle``
    the verbs are given; :func:`lds_allocation` turns it into the buffer to allocate.

    Without a swizzle it is ``tensor.element_span``. The built-in swizzle (``lds_swizzle=True``)
    moves an element of the last axis within its 64-element group, so the last row reaches the end
    of its group: the span counts the last axis at :func:`_swizzled_row_length`. A row of length
    48 with a padded stride of 64, 8 rows, spans 496 elements but needs 512 swizzled. A swizzle
    callable must keep every position inside the descriptor's lengths; its span is the
    descriptor's.
    """
    if lds_swizzle is not True:
        return tensor.element_span
    lengths = tensor.lengths[:-1] + (_swizzled_row_length(tensor),)
    return TensorDesc(lengths, tensor.strides, tensor.dtype).element_span


def lds_allocation(
    tensor: TensorDesc, lds_swizzle: bool | Callable[[Any, list], list] = False
) -> tuple[Type, int]:
    """``(element type, count)`` of the flat LDS buffer the verbs need for ``tensor``, with the
    ``lds_swizzle`` they are given: ``element, count = lds_allocation(td, lds_swizzle)``, then
    ``b.smem_alloc(element, [count])``.

    The element is the tensor dtype's storage element (:func:`rocke.core.storage.storage_dtype`,
    the rule registers follow too), and the count is the storage elements that hold
    :func:`lds_element_span` elements (:func:`rocke.core.storage.elements_to_storage`): an f16
    tensor is held as f16, a tf32 one as i32, and 512 fp4e2m1 elements as 64 i32 words.
    """
    dtype = tensor.dtype
    span = lds_element_span(tensor, lds_swizzle)
    return storage_element_type(dtype), elements_to_storage(dtype.name, span)


def _check_builtin_swizzle(tensor: TensorDesc) -> None:
    """The built-in swizzle (``lds_swizzle=True``) permutes the LAST position inside 8-element
    blocks, which keeps each block contiguous only when the last axis is the buffer's stride-1 axis,
    and moves it within a 64-element group, so every other axis must step past a whole swizzled
    row (:func:`_swizzled_row_length`) or two rows would share elements. Refuse any other layout
    instead of scattering a vector run or overwriting a neighbouring row; a swizzle callable states
    its own rule."""
    strides = tensor.strides
    if strides[-1] != 1:
        where = (
            f"put it at axis {strides.index(1)}"
            if 1 in strides
            else "have no stride-1 axis"
        )
        raise ValueError(
            f"lds_swizzle=True needs the stride-1 axis last -- strides {tuple(strides)} {where}; "
            f"describe the buffer with its contiguous axis last or pass a swizzle callable"
        )
    row = _swizzled_row_length(tensor)
    for axis, (length, stride) in enumerate(zip(tensor.lengths[:-1], strides[:-1])):
        if length > 1 and stride < row:
            raise ValueError(
                f"lds_swizzle=True moves elements of the last axis within groups of "
                f"{_SWIZZLE_GROUP}, so a row of {tensor.lengths[-1]} reaches {row} elements, but "
                f"axis {axis} steps by {stride} -- rows would overlap; pad that stride to at least "
                f"{row} or pass a swizzle callable"
            )


def _lds_index(
    b: Any,
    window: TensorWindow,
    tile_desc: TileDesc,
    thread: Any,
    register: int,
    lds_swizzle: bool | Callable[[Any, list], list],
    base_index: Any,
    dtype: Any,
) -> Any:
    """The flat LDS storage-unit index of `register`'s run start: ``sum(position * stride)`` over
    the window's descriptor -- the same address rule as global memory -- in units of `dtype`'s LDS
    storage element (:func:`_unit_index`; the element index for every byte-or-wider dtype).

    Without a swizzle it is the lane base index (``base_index``, from :func:`_lane_base_index` in
    storage units, emitted once per access) plus the register's compile-time offset: consecutive runs
    differ by a constant, which the backend folds into the instruction offset and pairs into
    ``ds_read2`` / ``ds_write2``. A swizzle is not linear, so a swizzled run rebuilds its positions,
    swizzles them and linearises the result (``base_index`` is unused then).

    The swizzle sees the position on EVERY tensor axis, leading axes (their origins) first, so an
    element's swizzled address does not depend on the rank of the tile that reaches it.
    """
    if not lds_swizzle:
        return _register_index(
            b, window, tile_desc, thread, base_index, register, dtype
        )
    coords = emit_tensor_coordinates(b, tile_desc.layout, thread, register)
    lead = leading_rank(window, len(coords))
    leading = [_as_value(b, window.origin[axis]) for axis in range(lead)]
    swizzle = _swizzle_lds_positions if lds_swizzle is True else lds_swizzle
    swizzled = swizzle(b, leading + _positions(b, window, coords))
    return _unit_index(b, _address(b, window, swizzled[lead:], swizzled[:lead]), dtype)


def _checked_lds_base_index(
    verb: str,
    b: Any,
    buffer: Any,
    window: TensorWindow,
    tile_desc: TileDesc,
    thread: Any,
    lds_swizzle: bool | Callable[[Any, list], list],
) -> Any:
    """Check the LDS buffer (and the built-in swizzle's layout rule), then return the lane base
    index, in storage units, the unswizzled runs add their offsets to (``None`` when a swizzle is
    active).
    """
    if lds_swizzle is True:
        _check_builtin_swizzle(window.tensor)
    _check_lds_buffer(verb, buffer, window.tensor, lds_swizzle)
    if lds_swizzle:
        return None
    base_index = _lane_base_index(b, window, tile_desc, thread)[1]
    return _unit_index(b, base_index, window.tensor.dtype)


def _swizzle_vw(lds_swizzle: Any, dist_vw: int, align: int) -> int:
    """Resolve the LDS access width when a swizzle is active, with a fail-fast range check.

    A swizzle relocates whole units of its granularity, so the access must not span wider than that
    unit. The built-in swizzle (``lds_swizzle=True``) keeps blocks of :data:`_SWIZZLE_BLOCK`
    elements contiguous, so its access is at most one block: a 16-wide 8-bit run would cross into
    the next block, which the swizzle moves elsewhere. A packed sub-byte dtype is refused under any
    swizzle (:func:`_check_lds_buffer`), so every width counted here is in elements. A callable
    declares its granularity via a ``vw_elems`` attribute (default = one dword). The chosen width is
    checked to satisfy ``1 <= vw <= dist_vw`` (the distribution's natural contiguous run) -- wider is
    unrepresentable.
    """
    if lds_swizzle is True:
        return min(dist_vw, _SWIZZLE_BLOCK)
    if not callable(lds_swizzle):
        return dist_vw
    want = getattr(lds_swizzle, "vw_elems", max(1, 4 // align))
    if want < 1:
        raise ValueError(f"lds_swizzle vw_elems={want} invalid -- must be >= 1")
    # Cap at the distribution's natural run: the access can never be wider than the layout is
    # contiguous (a scalar-run distribution stays scalar; the swizzle then applies per element).
    # Result is guaranteed in [1, dist_vw].
    return min(want, dist_vw)


def lds_access_units(
    tile_desc: TileDesc,
    window: TensorWindow,
    lds_swizzle: bool | Callable[[Any, list], list],
    *,
    verb: str,
    packed_runs_aligned: bool = False,
) -> int:
    """Storage units one LDS access of `window`'s tensor moves for `tile_desc`, as
    :func:`load_fragment` and :func:`store_fragment` choose it with the same `lds_swizzle` and
    `packed_runs_aligned`: the widest contiguous register run along the stride-1 axis, at most 16
    bytes (:func:`~rocke.helpers.tiling.clipping.contiguous_run`), capped to the swizzle's
    granularity. It is the one width rule of the LDS verbs, which
    :mod:`rocke.helpers.tiling.lds_conflict` maps. `verb` names the caller in any error: a packed
    dtype whose runs are not whole 32-bit words raises ``ValueError`` (see :func:`load_fragment`).
    """
    dtype = window.tensor.dtype
    vw = contiguous_run(
        tile_desc,
        window,
        dtype,
        lds=True,
        verb=verb,
        packed_runs_aligned=packed_runs_aligned,
    )
    return _swizzle_vw(lds_swizzle, vw, storage_unit_bytes(dtype))


def _lds_load_units(b: Any, buffer: Any, index: Any, unit: Any, count: int) -> Any:
    """Load `count` consecutive `unit` storage elements from the LDS `buffer` at `index`.

    A run of 8-bit elements is read as ``<count x i8>`` and, for any other 8-bit `unit` (fp8, bf8,
    u8), bitcast back to it, so the read claims the alignment of a byte run (``align 8`` for 8
    bytes), the alignment ``store_fragment`` writes it with, whatever width the lowering assumes
    for an 8-bit float element; core's LDS loads have no u8 form. The bitcast changes no bits.
    """
    if dtype_info(unit.name).encoded_bits != 8:
        return b.smem_load_vN(buffer, index, dtype=unit, n=count)
    loaded = b.smem_load_vN(buffer, index, dtype=I8, n=count)
    return loaded if unit == I8 else b.vec_bitcast(loaded, VectorType(unit, count))


def _access_coordinates(
    b: Any,
    window: TensorWindow,
    tile_desc: TileDesc,
    thread: Any,
    origins: tuple[AffineCoord, ...],
    width: int,
) -> list[tuple[AffineCoord, ...]]:
    """One coordinate tuple per access (``width`` registers from register ``0, width, ...``), one
    split coordinate per tensor axis, for tensor_transforms' ``emit_accesses``.

    A leading axis is its origin. A tile axis is its origin plus the layout's per-lane term
    (emitted once per call; its exact range comes from the layout) plus the first register's
    compile-time offset. An origin's own per-lane part (a wave offset) is added to the layout's,
    once per call, so each coordinate keeps one per-lane part."""
    layout = tile_desc.layout
    lead = leading_rank(window, len(tile_desc.shape))
    lanes = lane_terms(layout)
    lane_values = emit_coordinates_for_register(
        b, layout, emit_lane_contributors(b, layout, thread), 0
    )
    bases = list(origins)
    for tile_axis, term in enumerate(lanes):
        if term.extent == 1:
            continue
        axis = lead + tile_axis
        origin = origins[axis]
        lane, lane_range = lane_values[tile_axis], Interval(0, term.extent)
        congruence = Congruence(term.step, 0)
        if origin.lane is not None:
            lane = b.add(origin.lane, lane)
            lane_range = origin.lane_range.plus(lane_range)
            congruence = origin.lane_congruence.plus(congruence)
        bases[axis] = AffineCoord(
            origin.const, origin.uniform, lane, lane_range, congruence
        )
    accesses = []
    for register in range(0, tile_desc.register_count, width):
        offsets = register_coord_offsets(layout, register)
        accesses.append(
            tuple(
                (
                    base + AffineCoord.of_int(offsets[axis - lead])
                    if axis >= lead
                    else base
                )
                for axis, base in enumerate(bases)
            )
        )
    return accesses


def _placed_load(
    b: Any,
    value: Any,
    loaded: Any,
    dtype: Any,
    register_count: int,
    register: int,
    registers: int,
) -> Any:
    """`value` with the access `loaded` (one storage unit, or a vector of them) written into the
    storage registers that hold registers ``[register, register + registers)``
    (:func:`~rocke.helpers.tiling.fragments.storage_slots`)."""
    slots = storage_slots(dtype, register_count, register, registers)
    if len(slots) == 1:
        return b.vec_insert(value, loaded, slots[0])
    return move_registers_into(b, value, loaded, enumerate(slots))


def load_fragment(
    b: Any,
    ptr: Any,
    window: TensorWindow,
    tile_desc: TileDesc,
    thread: Any,
    *,
    pad: Any = 0,
    coherency: int = 0,
    lds_swizzle: bool | Callable[[Any, list], list] = False,
    packed_runs_aligned: bool = False,
) -> Fragment:
    """Generic per-lane load: memory (`ptr` + `window`) -> `Fragment`, driven by `tile_desc.layout`.

    ONE verb for A, B, C (and later index/scale) -- the operand difference is the window's
    TensorDesc (strides) + the tile_desc. `ptr` is the SOURCE the fragment is loaded from: a global
    ``ptr<...>`` (VMEM) OR an LDS ``smem<...>`` buffer from ``smem_alloc`` -- the load op is chosen
    from the source (:func:`is_lds`), so the same verb stages global<->register and LDS<->register.
    The fragment's dtype IS ``window.tensor.dtype`` (nothing is baked in); its registers are read as
    that dtype's storage units (:attr:`Fragment.storage_type`: i32 for tf32, whole i32 words for a
    packed sub-byte dtype, whose runs must be whole words). In both spaces an element's index is
    ``sum(position * stride)`` over the window's descriptor.

    A global load reads 0 for every element outside the tensor's ``[0, length)`` on some axis, and
    never touches it. Which sides need a run-time check is decided at build time by the shared
    bound-check rule (:func:`~rocke.helpers.tiling.clipping.explain_bounds_checks` reports the same
    decision): a window proven inside the tensor loads unmasked, a checked one masks each access by
    its validity. An LDS buffer is flat and the descriptor is its layout, so it takes int lengths
    and strides only (rocKE allocates LDS statically, with a fixed size); the buffer must be rank 1
    and at least the :func:`lds_allocation` for the tensor -- its storage element, with room for
    its span (refused otherwise); LDS loads are unclipped.
    `pad` is the fill of an element outside the tensor: only 0 is implemented, and any other
    value is refused (``NotImplementedError``). `coherency` is reserved: any value but its default
    0 is refused (``NotImplementedError``).

    A rank-t tile covers the window's last t axes (t <= the window's rank, refused otherwise); each
    leading axis is read at its origin.

    A packed sub-byte dtype (fp4, fp6) is accessed in whole 32-bit words, so the window's origin on
    the stride-1 axis, and in global memory the tensor's length along it, must be multiples of its
    whole-word group (8 elements for 4 bits, 16 for 6 bits). A compile-time origin or length is
    checked; a runtime one is refused unless ``packed_runs_aligned=True`` states that it is such a
    multiple, because a runtime origin off the group would be rounded down and a runtime length
    inside a group would leave the rest of the group unmasked, both without an error.
    ``packed_runs_aligned=True`` with any other dtype raises ``ValueError``: its runtime origins
    and lengths are already safe.
    """
    _refuse_nonzero_pad("load_fragment", pad)
    _refuse_coherency("load_fragment", coherency)
    _check_packed_runs_aligned_applies("load_fragment", window, packed_runs_aligned)
    check_tile_rank("load_fragment", window, tile_desc)
    dtype = window.tensor.dtype
    register_count = tile_desc.register_count
    if is_lds(ptr):
        window.tensor._require_static_for_lds("load_fragment")
        # Storage units per access (>1 -> one wide load per run) and the registers they hold.
        vw = lds_access_units(
            tile_desc,
            window,
            lds_swizzle,
            verb="load_fragment",
            packed_runs_aligned=packed_runs_aligned,
        )
        step = storage_to_elements(dtype.name, vw)
        storage = storage_vector_type(dtype, register_count)
        unit = storage.elem
        value = b.zero_vec(unit, storage.count)
        # LDS source: one flat storage-unit index per run (wide when contiguous), lane base once.
        base_index = _checked_lds_base_index(
            "load_fragment", b, ptr, window, tile_desc, thread, lds_swizzle
        )
        for register in range(0, register_count, step):
            index = _lds_index(
                b, window, tile_desc, thread, register, lds_swizzle, base_index, dtype
            )
            loaded = _lds_load_units(b, ptr, index, unit, vw)
            slots = storage_slots(dtype, register_count, register, step)
            value = move_registers_into(b, value, loaded, enumerate(slots))
        return Fragment(tile_desc, dtype, value)
    plan, origins = plan_window(
        "load_fragment",
        b,
        ptr,
        window,
        tile_desc,
        packed_runs_aligned=packed_runs_aligned,
    )
    vw = plan.vector_width
    units = elements_to_storage(dtype.name, vw)
    claim = access_alignment(b, ptr, window.tensor, origins, tile_desc, vw)
    storage = storage_vector_type(dtype, register_count)
    unit = storage.elem
    value = b.zero_vec(unit, storage.count)
    if plan.form is GlobalForm.INDEX32 and units > 1:
        # Every side proven and every offset inside i32: one i32 storage-unit index from the
        # pointer, and one vector load per run.
        for register in range(0, register_count, vw):
            coords = emit_tensor_coordinates(b, tile_desc.layout, thread, register)
            address = _unit_index(
                b, _address(b, window, _positions(b, window, coords)), dtype
            )
            loaded = b.global_load_vN(ptr, address, unit, units, align=claim)
            value = _placed_load(b, value, loaded, dtype, register_count, register, vw)
        return Fragment(tile_desc, dtype, value)
    if plan.form is GlobalForm.INDEX32:
        # One storage unit per load, addressed as store_fragment addresses its stores: the lane
        # base index once, then each register's compile-time offset, the form the backend
        # vectorizers can merge (see store_fragment).
        _, base_index = _lane_base_index(b, window, tile_desc, thread)
        base_index = _unit_index(b, base_index, dtype)
        for register in range(0, register_count, vw):
            address = _register_index(
                b, window, tile_desc, thread, base_index, register, dtype
            )
            loaded = b.global_load(ptr, address, unit, align=claim)
            value = _placed_load(b, value, loaded, dtype, register_count, register, vw)
        return Fragment(tile_desc, dtype, value)
    accesses = _access_coordinates(b, window, tile_desc, thread, origins, vw)
    loads = load_accesses(b, ptr, window.tensor, accesses, plan, claim)
    for register, loaded in zip(range(0, register_count, vw), loads):
        value = _placed_load(b, value, loaded, dtype, register_count, register, vw)
    return Fragment(tile_desc, dtype, value)


def _unit_addresses(b: Any, address: Any, count: int) -> Iterator[Any]:
    """The addresses of `count` consecutive storage units from `address`: `address`, then
    `address` plus each constant offset. Each is emitted as it is drawn, so the accesses that
    consume them keep their place in the IR."""
    for offset in range(count):
        yield address if offset == 0 else b.add(address, b.const_i32(offset))


def _stored_unit(b: Any, fragment: Fragment, slot: int, out_dtype: Any) -> Any:
    """Storage register `slot` of `fragment`, cast to `out_dtype` (:func:`_cast_element`)."""
    return _cast_element(
        b, b.vec_extract(fragment.value, slot), fragment.dtype, out_dtype
    )


def _stored_vector(
    b: Any, fragment: Fragment, slots: Sequence[int], out_dtype: Any
) -> Any:
    """Storage registers `slots` of `fragment` gathered for one access and cast to `out_dtype`:
    the one unit of a single slot, else a vector of the units in slot order, built element by
    element (:func:`_stored_unit`)."""
    if len(slots) == 1:
        return _stored_unit(b, fragment, slots[0], out_dtype)
    vector = b.zero_vec(storage_element_type(out_dtype), len(slots))
    for i, slot in enumerate(slots):
        vector = b.vec_insert(vector, _stored_unit(b, fragment, slot, out_dtype), i)
    return vector


def _global_store_units(
    b: Any, ptr: Any, address: Any, units: list[Any], align: int
) -> None:
    """Store `units` at consecutive storage-unit addresses from `address`, one scalar store each."""
    for unit_address, value in zip(_unit_addresses(b, address, len(units)), units):
        b.global_store(ptr, unit_address, value, align=align)


def store_fragment(
    b: Any,
    ptr: Any,
    window: TensorWindow,
    fragment: Fragment,
    thread: Any,
    *,
    coherency: int = 0,
    lds_swizzle: bool | Callable[[Any, list], list] = False,
    packed_runs_aligned: bool = False,
) -> None:
    """Generic per-lane store: `Fragment` -> memory (`ptr` + `window`), casting the fragment
    dtype to ``window.tensor.dtype`` only along the honest path (identity or f32->{f16,bf16}).

    M1 keeps the explicit per-element scatter + cast; the general MMA->memory relayout is
    reserved -- this is not a transparent memcpy. `ptr` is the DEST: a global ``ptr<...>`` OR an LDS
    ``smem<...>`` buffer -- the store op is chosen from the dest (:func:`is_lds`). A global store
    writes no element outside the tensor's ``[0, length)`` on some axis, and touches none; the
    checks are decided as for :func:`load_fragment`. LDS stores address the flat buffer through the
    window's strides, exactly like global stores, after the same buffer checks as
    :func:`load_fragment` (unclipped). A rank-t fragment covers the window's last t axes, as in
    :func:`load_fragment`. `coherency` is reserved: any value but its default 0 is refused
    (``NotImplementedError``). A packed sub-byte dtype follows :func:`load_fragment`'s rule for the
    window's origin and the tensor's length on the stride-1 axis, ``packed_runs_aligned``
    included.

    A store through a view whose strides provably map two positions to one element (a stride 0,
    rows longer than their int stride, a sliding-window view) is refused at build: two lanes would
    race on that element. A view the build can decide neither way (a runtime row stride over a
    runtime row length with no stated relation between them) is trusted, as the caller describes
    it. Loading through any view is fine.

    A register run is gathered into one vector element by element, each cast on its way out, so it
    is not a pure register move.
    """
    _refuse_coherency("store_fragment", coherency)
    _check_packed_runs_aligned_applies("store_fragment", window, packed_runs_aligned)
    tile_desc = fragment.tile_desc
    check_tile_rank("store_fragment", window, tile_desc)
    if is_lds(ptr):
        window.tensor._require_static_for_lds("store_fragment")
    _refuse_proven_overlap(window.tensor)
    out_dtype = window.tensor.dtype
    register_count = tile_desc.register_count
    if is_lds(ptr):
        # Wide LDS stores when the innermost register run is contiguous (ds_write_b{32,64,128}).
        vw = lds_access_units(
            tile_desc,
            window,
            lds_swizzle,
            verb="store_fragment",
            packed_runs_aligned=packed_runs_aligned,
        )
        step = storage_to_elements(out_dtype.name, vw)
        lds_base_index = _checked_lds_base_index(
            "store_fragment", b, ptr, window, tile_desc, thread, lds_swizzle
        )
        for register in range(0, register_count, step):
            index = _lds_index(
                b,
                window,
                tile_desc,
                thread,
                register,
                lds_swizzle,
                lds_base_index,
                out_dtype,
            )
            slots = storage_slots(fragment.dtype, register_count, register, step)
            if vw & (vw - 1):
                # No LDS vector store of this width (a 3-word packed group): one store per word.
                for i, slot in enumerate(slots):
                    el = _stored_unit(b, fragment, slot, out_dtype)
                    b.smem_store_vN(ptr, [b.add(index, b.const_i32(i))], el, 1)
            else:
                b.smem_store_vN(
                    ptr, [index], _stored_vector(b, fragment, slots, out_dtype), vw
                )
        return
    plan, origins = plan_window(
        "store_fragment",
        b,
        ptr,
        window,
        tile_desc,
        packed_runs_aligned=packed_runs_aligned,
    )
    vw = global_store_width(plan, out_dtype)
    claim = access_alignment(b, ptr, window.tensor, origins, tile_desc, vw)
    if plan.form is GlobalForm.INDEX32:
        # Every side proven and every offset inside i32: compute the LANE base index ONCE (register
        # 0 = the thread-only index), then emit each store as base + <compile-time constant> -- the
        # fixed per-register coordinate offset linearized by the strides. Consecutive registers'
        # addresses then differ by a constant, which the backend store vectorizer merges into wide
        # dwordx4 transactions; re-deriving the full address per register (the lane mod/div rebuilt
        # each time) leaves every store a distinct expression it cannot relate. Bit-exact with the
        # per-register reconstruction by linearity of _address. Each access is one element, or the
        # words of one whole-word group of packed data, stored one at a time.
        _, base_index = _lane_base_index(b, window, tile_desc, thread)
        base_index = _unit_index(b, base_index, out_dtype)
        for register in range(0, register_count, vw):
            address = _register_index(
                b, window, tile_desc, thread, base_index, register, out_dtype
            )
            slots = storage_slots(fragment.dtype, register_count, register, vw)
            stored = [_stored_unit(b, fragment, slot, out_dtype) for slot in slots]
            _global_store_units(b, ptr, address, stored, claim)
        return
    accesses = _access_coordinates(b, window, tile_desc, thread, origins, vw)
    values = [
        _stored_vector(
            b,
            fragment,
            storage_slots(fragment.dtype, register_count, register, vw),
            out_dtype,
        )
        for register in range(0, register_count, vw)
    ]
    store_accesses(b, ptr, window.tensor, accesses, values, plan, claim)
