# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Extract the device ELF from a FlyDSL CompiledFunction."""

from __future__ import annotations

from typing import Any

_ELF_MAGIC = b"\x7fELF"


class HsacoExtractionError(RuntimeError):
    """The compiled artifact did not contain a recoverable code object."""


def hsaco_from_compiled(cf: Any, where: str) -> bytes:
    """Return the single ELF code object from ``cf.binaries()``."""
    blobs = cf.binaries()
    if not blobs:
        raise HsacoExtractionError(
            f"{where}: compiled function returned no GPU code objects"
        )
    if len(blobs) > 1:
        names = ", ".join(sorted(blobs))
        raise HsacoExtractionError(
            f"{where}: expected one GPU code object, found {len(blobs)}: {names}"
        )
    sym, blob = next(iter(blobs.items()))
    if not isinstance(blob, (bytes, bytearray)):
        raise HsacoExtractionError(
            f"{where}: code object {sym!r} has type {type(blob).__name__}, "
            "expected bytes"
        )
    if blob[: len(_ELF_MAGIC)] != _ELF_MAGIC:
        raise HsacoExtractionError(
            f"{where}: code object {sym!r} ({len(blob)} bytes, starting "
            f"{bytes(blob[:4])!r}) is not an ELF"
        )
    return bytes(blob)
