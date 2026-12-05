# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR stability test for the DSA top-k kernel (both arches).

Pins the Python-lowered LLVM IR for a few representative top-k specs on gfx942
and gfx950. The kernel is arch-neutral, but the lowered IR carries the arch
target, so the SHAs differ per arch; one arch-keyed golden holds both. CPU-only:
no GPU, no comgr. This is the byte-identity anchor for the DSA top-k family (the
same golden-sha tier the indexer takes; there is no hand-written C++ mirror).

Run or re-bless from ``rocke/library``::

    python tests/test_dsa_topk_golden.py --write

Review the IR change before re-blessing the hashes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Callable

import pytest

_TESTS = Path(__file__).resolve().parent
_LIBRARY = _TESTS.parent
_PLATFORM_PYTHON = _LIBRARY.parent / "platform" / "python"
_GOLDEN = _TESTS / "golden" / "dsa_topk_ir_sha256.json"
_SCHEMA = "dsa_topk.ir_golden_sha256/v1"
_ARCHES = ("gfx942", "gfx950")

for _path in (str(_LIBRARY), str(_PLATFORM_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rocke.core.ir_golden import (  # noqa: E402
    GOLDEN_ALIASES,
    GOLDEN_FLAVORS,
    GOLDEN_PROFILE_FLAVORS,
)


def _cases() -> dict[str, Callable]:
    """Representative builders, arch-neutral (the arch is applied at lower time).

    seqlen_q, seqlen_k and k are runtime kernel arguments, so they do not change
    the emitted IR and are kept small. What does change it is the tile: the
    digit width sets the pass count and the bin count, and the block size sets
    the scan width, so the cases cover the shipped 8-bit tile, the narrower
    4-bit tile (twice the passes, a sixteenth of the bins), and a single-wave
    block.
    """
    from kernels.common.dsa_topk import TopkSpec, TopkTileSpec, build_dsa_topk

    def case(block: int, bits: int):
        return lambda: build_dsa_topk(
            TopkSpec(
                seqlen_q=8,
                seqlen_k=1024,
                k=64,
                tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
            )
        )

    return {
        "radix8_b256": case(256, 8),
        "radix4_b256": case(256, 4),
        "radix4_b64": case(64, 4),
        "radix8_b1024": case(1024, 8),
    }


def _sha_for(build: Callable, arch: str, flavor: str) -> tuple[str, int]:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    llvm = _lower_kernel_to_llvm_python(build(), arch=arch, llvm_flavor=flavor)
    data = llvm.encode("utf-8")
    return hashlib.sha256(data).hexdigest(), len(data)


def _build_doc() -> dict:
    cases = _cases()
    return {
        "schema": _SCHEMA,
        "aliases": GOLDEN_ALIASES,
        "arches": {
            arch: {
                "flavors": {
                    flavor: {
                        "cases": {
                            cid: {"sha256": sha, "bytes": nbytes}
                            for cid, build in cases.items()
                            for sha, nbytes in [_sha_for(build, arch, flavor)]
                        }
                    }
                    for flavor in GOLDEN_PROFILE_FLAVORS
                }
            }
            for arch in _ARCHES
        },
    }


@pytest.mark.parametrize("flavor", GOLDEN_FLAVORS)
@pytest.mark.parametrize("arch", _ARCHES)
def test_dsa_topk_ir_matches_golden(arch: str, flavor: str):
    assert _GOLDEN.exists(), (
        f"missing top-k golden fixture; generate it with "
        f"`python {Path(__file__).name} --write`"
    )
    golden = json.loads(_GOLDEN.read_text())
    assert golden.get("schema") == _SCHEMA
    assert arch in golden.get("arches", {}), f"no golden recorded for arch {arch!r}"

    assert golden.get("aliases", {}) == GOLDEN_ALIASES
    golden_flavor = golden.get("aliases", {}).get(flavor, flavor)
    arch_doc = golden["arches"][arch]
    assert set(arch_doc.get("flavors", {})) == set(GOLDEN_PROFILE_FLAVORS)
    assert golden_flavor in arch_doc.get("flavors", {}), (
        f"no {arch} top-k golden recorded for LLVM flavor {flavor!r}; "
        "review and re-bless the fixture"
    )

    cases = _cases()
    recorded = arch_doc["flavors"][golden_flavor]["cases"]
    assert set(recorded) == set(cases), (
        f"{arch} top-k golden case set drifted: "
        f"recorded={sorted(recorded)}, current={sorted(cases)}"
    )

    drift = []
    for cid, build in cases.items():
        want = recorded[cid]["sha256"]
        got, nbytes = _sha_for(build, arch, flavor)
        if got != want:
            drift.append(
                f"{cid}: {want} -> {got} ({recorded[cid]['bytes']} -> {nbytes} bytes)"
            )
    assert not drift, f"{arch} top-k LLVM IR drift vs golden:\n  " + "\n  ".join(drift)


if __name__ == "__main__":
    if "--write" in sys.argv:
        _GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        _GOLDEN.write_text(json.dumps(_build_doc(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {_GOLDEN}")
    else:
        for _arch in _ARCHES:
            for _flavor in GOLDEN_FLAVORS:
                test_dsa_topk_ir_matches_golden(_arch, _flavor)
        print("PASS")
