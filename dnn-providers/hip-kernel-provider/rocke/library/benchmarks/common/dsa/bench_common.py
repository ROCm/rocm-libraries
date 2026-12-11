# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Argument helpers the DSA benchmarks share."""

from __future__ import annotations

import argparse

ARCH_CHOICES = ("gfx942", "gfx950")


def ints(s: str) -> list[int]:
    """Parse a comma-separated sweep list, tolerating trailing commas."""
    return [int(x) for x in s.split(",") if x.strip()]


def add_arch_argument(ap: argparse.ArgumentParser) -> None:
    """Add ``--arch``, defaulting to the device rather than to a fixed target.

    A hardcoded default silently cross-compiles: running the benchmark on one
    part with the other part's default built a code object for the wrong target
    and the launch failed at module load with ``no kernel image is available``,
    which reads like a kernel bug rather than a wrong flag. Resolving from the
    device makes the common case correct and leaves the flag for the uncommon
    one.
    """
    ap.add_argument(
        "--arch",
        default=None,
        choices=list(ARCH_CHOICES),
        help="target to compile for; defaults to the device the bench runs on",
    )


def resolve_arch(ap: argparse.ArgumentParser, ns: argparse.Namespace) -> None:
    """Fill in ``ns.arch`` from the live device when the flag was not given."""
    if ns.arch is not None:
        return
    from rocke.runtime.hip_module import get_device_arch

    ns.arch = get_device_arch(0)
    if ns.arch is None:
        ap.error("no HIP device found; pass --arch gfx942 or --arch gfx950")
