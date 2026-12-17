# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The output of a parity emitter that lowers one built kernel at several LLVM flavors.

A golden check of every LLVM flavor builds each config's kernel once and lowers
it at each flavor (``python_batch_worker.py --flavor``). The emitter's
``ll-at-flavors`` mode prints the acknowledgement line before it selects or
builds anything, then one frame per flavor, with the byte count of the UTF-8
text that follows the frame line::

    ; rocke ll-at-flavors
    ; rocke llvm-flavor <flavor> <IR bytes>
    <IR>

or, for a flavor whose lowering raised (its traceback goes to stderr)::

    ; rocke llvm-flavor <flavor> failed

The acknowledgement tells a config the builder refused (no frame follows) apart
from an emitter that does not implement the mode (no acknowledgement). The mode
takes its flavors as one comma-separated argument (``flavor_list_argument``).

The mode rests on one premise: building a kernel does not depend on the LLVM
flavor, which only its lowering reads. The kernel is built once, under the
process's own flavor, and lowered at each flavor named; a builder that read the
flavor would make every other flavor's frame differ from what a process of that
flavor emits, which the golden check of every flavor reports.
"""

from __future__ import annotations

__all__ = [
    "LL_AT_FLAVORS_ACKNOWLEDGEMENT",
    "LL_AT_FLAVORS_MODE",
    "flavor_list_argument",
    "flavors_of_argument",
    "llvm_flavor_frame",
    "split_llvm_flavor_frames",
]

LL_AT_FLAVORS_MODE = "ll-at-flavors"
LL_AT_FLAVORS_ACKNOWLEDGEMENT = f"; rocke {LL_AT_FLAVORS_MODE}\n"
_FRAME_PREFIX = "; rocke llvm-flavor "
_FAILED = "failed"


def flavor_list_argument(flavors: list[str]) -> str:
    """The one command-line argument that names ``flavors``, in order."""
    return ",".join(flavors)


def flavors_of_argument(argument: str) -> list[str]:
    """The flavors one ``flavor_list_argument`` names, in order; empty names
    (a stray comma) are left out."""
    return [flavor for flavor in argument.split(",") if flavor]


def llvm_flavor_frame(flavor: str, text: str | None) -> str:
    """One flavor's frame: its frame line and ``text``, the IR the kernel
    lowered to at ``flavor``, or the failure line when ``text`` is None."""
    if text is None:
        return f"{_FRAME_PREFIX}{flavor} {_FAILED}\n"
    return f"{_FRAME_PREFIX}{flavor} {len(text.encode('utf-8'))}\n{text}"


def split_llvm_flavor_frames(output: bytes) -> dict[str, bytes | None] | None:
    """Each flavor's IR in an ``ll-at-flavors`` ``output``, in output order: its
    bytes, or None for a flavor whose lowering failed. An output with no frame
    after the acknowledgement maps no flavor (the builder refused the config).

    Returns None when ``output`` does not start with the acknowledgement: the
    emitter does not implement the mode. Raises ValueError for a frame line that
    is malformed or a frame that is cut short."""
    acknowledgement = LL_AT_FLAVORS_ACKNOWLEDGEMENT.encode("utf-8")
    if not output.startswith(acknowledgement):
        return None
    prefix = _FRAME_PREFIX.encode("utf-8")
    frames: dict[str, bytes | None] = {}
    position = len(acknowledgement)
    while position < len(output):
        line_end = output.find(b"\n", position)
        line = output[position : line_end if line_end >= 0 else len(output)]
        if line_end < 0 or not line.startswith(prefix):
            raise ValueError(
                f"split_llvm_flavor_frames failed - line={line[:80]!r}, expected "
                f"'{_FRAME_PREFIX}<flavor> <IR bytes>' and a newline"
            )
        flavor, _, size = line[len(prefix) :].decode("utf-8").partition(" ")
        position = line_end + 1
        if size == _FAILED:
            frames[flavor] = None
            continue
        if not size.isdigit():
            raise ValueError(
                f"split_llvm_flavor_frames failed - byte count={size!r} of flavor "
                f"{flavor!r}, expected a whole number or {_FAILED!r}"
            )
        end = position + int(size)
        if end > len(output):
            raise ValueError(
                f"split_llvm_flavor_frames failed - IR bytes={len(output) - position} "
                f"of flavor {flavor!r}, expected {size}"
            )
        frames[flavor] = output[position:end]
        position = end
    return frames
