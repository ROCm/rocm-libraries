# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR byte-stability test for the DSA top-k kernel (gfx942 / gfx950).

Hashes the Python-lowered LLVM IR (SHA256) of representative top-k specs and
compares against a checked-in per-flavor golden fixture, catching unintended
codegen drift. Pure text lowering -- no GPU / no comgr required. Every flavor in
``LLVM_FLAVORS`` is checked from any host, through the shared
``rocke.core.ir_golden`` comparator, so a newly added flavor fails here until
the fixture is re-recorded.

Each case is recorded once per arch, and the arch is part of the case id. For
this family the two recordings are expected to be byte-identical, because the
body uses only the histogram, scan and atomic-add primitives both targets carry
and nothing that makes the lowering arch-dependent. That is not a redundancy to
delete: ``test_dsa_topk_golden_is_arch_neutral`` asserts the equality outright,
which turns the second arch from a duplicate into the check that fails the day
someone adds an arch-specific path to an instance documented as arch-neutral.

This golden is library-owned rather than a family of the platform parity
harness: the harness lives in ``platform/`` and may not grow a new import of a
library kernel (``platform/tests/test_library_reach.py``). There is no C++ twin of
the builder, spec or dispatch for this family (``dsl_docs/development/known_gaps.md``
§9), but the C++ lowerer is family-agnostic:
``test_attention_ir_cpp_parity.py`` lowers these same cases through both engines
and requires byte-identical IR.

Re-record, from the rocke directory::

    python tools/golden.py rerecord dsa_topk

Re-recording is a deliberate act, never a way to turn red green: a hash that
moved without a matching, explained emission change is a defect, not a stale
fixture.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

_GOLDEN = Path(__file__).resolve().parent / "golden" / "dsa_topk_ir_sha256.json"
# This golden's name in the golden index, printed in its re-record command.
_GOLDEN_NAME = "dsa_topk"
_SCHEMA = "dsa_topk.ir_golden_sha256/v2"
from kernels.common.dsa_topk import topk_tile_space  # noqa: E402

_ARCHES = ("gfx942", "gfx950")

# Pin the ``library/`` root ahead of everything on sys.path. When this file is
# run directly Python puts ``tests/`` on sys.path[0], where ``tests/dispatch/``
# would shadow the real ``library/dispatch`` package. Harmless under pytest.
_LIB_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path and sys.path[0] != _LIB_ROOT:
    sys.path.insert(0, _LIB_ROOT)

# (block_size, bits_per_pass). seqlen_q, seqlen_k and k are runtime kernel
# arguments, so they do not change the emitted IR and are kept small. What does
# change it is the tile: the digit width sets the pass count and the bin count,
# and the block size sets the scan width. The cases cover the shipped 8-bit
# tile, the narrower 4-bit tile (twice the passes, a sixteenth of the bins), a
# single-wave block, and the widest block the validator admits.
_TILES = {f"radix{bits}_b{block}": (block, bits) for block, bits in topk_tile_space()}


def _cases() -> dict[str, tuple[str, Callable]]:
    """``cid -> (arch, zero-arg builder)``."""
    from kernels.common.dsa_topk import TopkSpec, TopkTileSpec, build_dsa_topk

    def case(arch: str, block: int, bits: int):
        return lambda: build_dsa_topk(
            TopkSpec(
                seqlen_q=8,
                seqlen_k=1024,
                k=64,
                tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
            ),
            arch=arch,
        )

    return {
        f"dsa_topk/{arch}/{name}": (arch, case(arch, block, bits))
        for arch in _ARCHES
        for name, (block, bits) in _TILES.items()
    }


@contextmanager
def _flavor_env(flavor: str):
    """Build and lower under one flavor: both engines resolve the flavor from
    the environment, so the cross-engine parity test sets it per flavor."""
    old = os.environ.get("ROCKE_LLVM_FLAVOR")
    os.environ["ROCKE_LLVM_FLAVOR"] = flavor
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = old


def _run(flavor: str) -> dict:
    """One flavor's golden sub-document. A build or lowering error propagates
    with its traceback, in the test and under ``--write`` alike, so a fixture is
    never recorded with a case that fails to lower."""
    # Naming the backend rather than calling lower_llvm's private Python entry
    # point. Both pin the Python lowering, but the private name is a toolchain
    # pin the gate refuses for a new file, and the allowlist only shrinks. The
    # flavor rides in on the env, so the lowering has to sit inside the context
    # manager, not after it.
    from rocke.helpers.compile import _lower_llvm_via_backend

    cases = {}
    for cid, (arch, build) in _cases().items():
        with _flavor_env(flavor):
            kernel = build()
            llvm = _lower_llvm_via_backend(
                kernel, arch=arch, backend="python", spec=None
            )
        data = llvm.encode("utf-8")
        cases[cid] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return {"cases": cases}


def _build_doc() -> dict:
    from rocke.core.ir_golden import GOLDEN_ALIASES, GOLDEN_PROFILE_FLAVORS

    return {
        "schema": _SCHEMA,
        "aliases": GOLDEN_ALIASES,
        "flavors": {fl: _run(fl) for fl in GOLDEN_PROFILE_FLAVORS},
    }


def _golden() -> dict:
    assert _GOLDEN.exists(), (
        f"missing top-k golden fixture {_GOLDEN.name}; record it from the rocke "
        f"directory with `python tools/golden.py rerecord {_GOLDEN_NAME}`"
    )
    golden = json.loads(_GOLDEN.read_text())
    assert golden.get("schema") == _SCHEMA
    return golden


def test_dsa_topk_golden_covers_every_case():
    """Every flavor holds exactly the case table. Without this, a case added to
    ``_cases()`` but never recorded would be silently skipped rather than
    failing, and a stale case id would keep pinning nothing."""
    from rocke.core.ir_golden import GOLDEN_FLAVORS, golden_subdocument

    golden = _golden()
    want = set(_cases())
    for flavor in GOLDEN_FLAVORS:
        sub = golden_subdocument(golden, flavor)
        assert sub is not None, flavor
        recorded = set(sub["cases"])
        assert recorded == want, (
            f"{flavor}: golden case set differs from the case table; "
            f"missing={sorted(want - recorded)} stale={sorted(recorded - want)}"
        )


def test_dsa_topk_golden_is_arch_neutral():
    """gfx942 and gfx950 must lower every tile to the same bytes.

    ``dsa_topk.md`` sells this instance as arch-neutral: the body uses only the
    histogram, scan and atomic-add primitives both targets carry, and no matrix
    cores. That claim had no check behind it, which left the per-arch dimension
    of this golden recording the same hash twice and proving nothing. Asserting
    the equality is what gives the second arch a job: an arch-specific path
    added later fails here, naming the tile, rather than passing quietly.

    If a future change makes the lowering legitimately arch-dependent, this test
    is the place to record that, not something to delete.
    """
    golden = _golden()
    for flavor, sub in golden["flavors"].items():
        cases = sub["cases"]
        for name in _TILES:
            a, b = f"dsa_topk/gfx942/{name}", f"dsa_topk/gfx950/{name}"
            assert cases[a]["sha256"] == cases[b]["sha256"], (
                f"{flavor}/{name}: gfx942 and gfx950 lower to different IR, but "
                f"this instance is documented as arch-neutral"
            )


def test_dsa_topk_ir_matches_golden():
    from rocke.core.golden_file import rerecord_hint
    from rocke.core.ir_golden import check_golden

    _golden()
    drift = check_golden(_GOLDEN, _run)
    assert not drift, (
        "DSA top-k IR drift vs golden:\n  "
        + "\n  ".join(drift)
        + "\n"
        + rerecord_hint(_GOLDEN_NAME)
    )


if __name__ == "__main__":
    if "--write" in sys.argv:
        from rocke.core.golden_file import write_golden_json

        write_golden_json(_GOLDEN, _build_doc())
        print(f"wrote {_GOLDEN}")
    else:
        test_dsa_topk_golden_covers_every_case()
        test_dsa_topk_ir_matches_golden()
        print("PASS")
