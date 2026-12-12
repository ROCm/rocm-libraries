"""Kernel argument signatures and launch limits, read out of the compiled code object.

The signature a descriptor records is derived from the object the packer just
compiled, never typed by a kernel author. A hand-authored arity restates the
same assumption that drifted -- the author edits the kernel and updates the
descriptor, or does neither -- so it catches typos and nothing else.

What the producer stores differs by kind, and both shapes appear in this tree:
clang++ `--offload-device-only` emits a clang offload bundle wrapping the device ELF, while the
ASM producers store a bare ELF. Sniff, do not assume.

Argument NAMES are producer-dependent: clang emits `.args[].name` for OpenCL,
where names are part of the ABI, and omits it for HIP `extern "C" __global__`
kernels, so every kernel on the `hip` path here has `name: None`. The ASM/aiter
objects do carry them. They are recorded when present and omitted when not.

Launch limits are read from the same kernel entry: `.max_flat_workgroup_size`,
which a kernel's `__launch_bounds__` sets and the compiler defaults otherwise, and
`.group_segment_fixed_size`, its static LDS in bytes. The runtime refuses a launch
whose block exceeds the first, or whose static plus dynamic LDS exceeds the
device's, so they too come from the object and never from an author.
"""

import struct

from . import sources
from .errors import HkpPackError

_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
_ELF_MAGIC = b"\x7fELF"

# ELF64 little-endian header offsets. Both are asserted rather than assumed:
# an amdgcn code object is always ELFCLASS64/ELFDATA2LSB, and anything else
# reaching here is a producer change this parser has not been taught about.
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_SHT_NOTE = 7

# NT_AMDGPU_METADATA, owner "AMDGPU": the msgpack document describing every
# kernel in the object. Code-object v3 and later; v2 used a YAML note under a
# different type and is not produced by any toolchain this packer supports.
_NT_AMDGPU_METADATA = 32
_AMDGPU_NOTE_OWNER = "AMDGPU"

# Arguments the compiler appends rather than the host marshalling them. Keeping
# them would make the recorded signature structurally incomparable with the
# pack's argument list.
_HIDDEN_KIND_PREFIX = "hidden_"

_AMDGCN_TRIPLE_MARKER = "-amdgcn-"


def _require_msgpack(where):
    """The msgpack module, imported at call time rather than at module import.

    --kpack-python-dir reaches sys.path only when load_kpack() runs, which is after
    this module was imported. Binding the name at import would cache the very failure
    the override exists to repair, so a run that supplied a good dependency directory
    would still be told msgpack is missing.
    """
    try:
        import msgpack
    except ImportError as exc:
        raise HkpPackError(
            f"{where}: reading a kernel signature needs the 'msgpack' module, which is "
            "not importable. It ships as a dependency of rocm_kpack; install it, or "
            "pass --kpack-python-dir pointing at an environment that has it."
        ) from exc
    return msgpack


def _align4(value):
    return (value + 3) & ~3


def amdgcn_object(data, where):
    """The amdgcn ELF inside `data`, unwrapping a clang offload bundle if present.

    A bundle holds one entry per offload target plus a host entry, which for a
    `--genco` compile is present but zero-length. Entries are selected on the
    triple carrying `-amdgcn-` rather than on position or on the arch name: the
    host entry's offset can coincide with the device entry's, so an index-based
    pick silently returns host bytes.
    """
    if data[: len(_ELF_MAGIC)] == _ELF_MAGIC:
        return data
    if data[: len(_BUNDLE_MAGIC)] != _BUNDLE_MAGIC:
        raise HkpPackError(
            f"{where}: code object is neither an ELF nor a clang offload bundle "
            f"(leading bytes {data[:8]!r})"
        )

    cursor = len(_BUNDLE_MAGIC)
    (count,) = struct.unpack_from("<Q", data, cursor)
    cursor += 8

    found = []
    for _ in range(count):
        offset, size, triple_len = struct.unpack_from("<QQQ", data, cursor)
        cursor += 24
        triple = data[cursor : cursor + triple_len].decode("utf-8", "replace")
        cursor += triple_len
        if _AMDGCN_TRIPLE_MARKER in triple:
            found.append((triple, offset, size))

    if not found:
        raise HkpPackError(
            f"{where}: clang offload bundle holds no amdgcn entry "
            f"({count} entries present)"
        )
    if len(found) > 1:
        triples = ", ".join(sorted(t for t, _, _ in found))
        raise HkpPackError(
            f"{where}: clang offload bundle holds {len(found)} amdgcn entries "
            f"({triples}); this packer compiles one arch per object"
        )

    _, offset, size = found[0]
    inner = data[offset : offset + size]
    if inner[: len(_ELF_MAGIC)] != _ELF_MAGIC:
        raise HkpPackError(
            f"{where}: clang offload bundle's amdgcn entry is not an ELF "
            f"(leading bytes {inner[:8]!r})"
        )
    return inner


def _metadata_document(elf, where):
    """The msgpack-decoded NT_AMDGPU_METADATA note, or raise."""
    unpacker = _require_msgpack(where)

    if elf[4] != _ELFCLASS64 or elf[5] != _ELFDATA2LSB:
        raise HkpPackError(
            f"{where}: code object is not a little-endian 64-bit ELF "
            f"(class {elf[4]}, data {elf[5]})"
        )

    (section_offset,) = struct.unpack_from("<Q", elf, 0x28)
    entry_size, section_count = struct.unpack_from("<HH", elf, 0x3A)

    for index in range(section_count):
        _, kind, _, _, offset, size, _, _, _, _ = struct.unpack_from(
            "<IIQQQQIIQQ", elf, section_offset + index * entry_size
        )
        if kind != _SHT_NOTE:
            continue
        cursor = offset
        end = offset + size
        while cursor < end:
            name_size, desc_size, note_type = struct.unpack_from("<III", elf, cursor)
            cursor += 12
            owner_bytes = elf[cursor : cursor + name_size].rstrip(b"\x00")
            owner = owner_bytes.decode("utf-8", "replace")
            cursor += _align4(name_size)
            descriptor = elf[cursor : cursor + desc_size]
            cursor += _align4(desc_size)
            if owner == _AMDGPU_NOTE_OWNER and note_type == _NT_AMDGPU_METADATA:
                return unpacker.unpackb(descriptor, raw=False, strict_map_key=False)

    raise HkpPackError(
        f"{where}: code object carries no AMDGPU metadata note, so its kernel "
        "signatures cannot be read"
    )


def exported_kernels(code_object, where):
    """Every kernel symbol `code_object` exports, sorted.

    Read from the object's own AMDGPU metadata, so it answers what the bytes
    contain and not what any descriptor says they do.
    """
    document = _metadata_document(amdgcn_object(code_object, where), where)
    kernels = document.get("amdhsa.kernels")
    if not kernels:
        raise HkpPackError(f"{where}: AMDGPU metadata note lists no kernels")
    return sorted(str(kernel.get(".name")) for kernel in kernels)


def _kernel_entry(code_object, symbol, where):
    """`symbol`'s entry in the `amdhsa.kernels` list of `code_object`'s metadata."""
    document = _metadata_document(amdgcn_object(code_object, where), where)

    kernels = document.get("amdhsa.kernels")
    if not kernels:
        raise HkpPackError(f"{where}: AMDGPU metadata note lists no kernels")

    for kernel in kernels:
        if kernel.get(".name") == symbol:
            return kernel

    present = sorted(str(k.get(".name")) for k in kernels)
    raise HkpPackError(
        f"{where}: code object has no kernel named '{symbol}'; it holds "
        f"{', '.join(present)}"
    )


def _signature_of(kernel):
    arguments = []
    for argument in kernel.get(".args") or []:
        kind = argument[".value_kind"]
        if kind.startswith(_HIDDEN_KIND_PREFIX):
            continue
        recorded = {
            "kind": kind,
            "size": argument[".size"],
            "offset": argument[".offset"],
        }
        name = argument.get(".name")
        if name is not None:
            recorded["name"] = name
        arguments.append(recorded)
    return arguments


def _launch_limits_of(kernel, symbol, where):
    limits = {}
    for key in sources.LAUNCH_LIMITS:
        field = f".{key}"
        if field not in kernel:
            raise HkpPackError(
                f"{where}: AMDGPU metadata of kernel '{symbol}' lacks '{field}', so "
                "its launch limits cannot be read"
            )
        value = kernel[field]
        if not sources.valid_launch_limit(key, value):
            raise HkpPackError(
                f"{where}: AMDGPU metadata of kernel '{symbol}' has '{field}' "
                f"{value!r}, not {sources.launch_limit_range(key)}"
            )
        limits[key] = value
    return limits


def kernel_signature(code_object, symbol, where):
    """The marshalled argument list of `symbol` within `code_object`.

    Returns a list of dicts in declaration order, one per argument the host is
    expected to pass: `kind`, `size`, `offset`, and `name` when the producer
    emitted one. Hidden arguments are excluded -- see the module docstring.

    An empty list is a legitimate answer for a kernel that takes no arguments
    and is distinct from a missing signature, which raises.
    """
    return _signature_of(_kernel_entry(code_object, symbol, where))


def kernel_launch_limits(code_object, symbol, where):
    """The launch limits `symbol` was compiled with, within `code_object`.

    Returns `{"max_flat_workgroup_size": n, "group_segment_fixed_size": n}`, read
    from the kernel's `.max_flat_workgroup_size` (the most work-items one block
    may hold) and `.group_segment_fixed_size` (its static LDS in bytes). A kernel
    entry lacking either, or holding a value outside `sources.LAUNCH_LIMITS`'
    range, raises: every code object a supported toolchain emits records both.
    """
    return _launch_limits_of(_kernel_entry(code_object, symbol, where), symbol, where)


def packed_kernel_fields(code_object, symbol, where):
    """What a packed kernel_source records about `symbol` from `code_object`:
    `signature` (see `kernel_signature`) and the launch limits (see
    `kernel_launch_limits`), from one parse of the metadata."""
    kernel = _kernel_entry(code_object, symbol, where)
    return {
        "signature": _signature_of(kernel),
        **_launch_limits_of(kernel, symbol, where),
    }
