# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR byte-stability test for the MLA decode kernels.

Pins the sha256 of the lowered LLVM IR of every decode kernel case, per golden
flavor (``tests/golden/mla_decode_ir_sha256.json``), so an unintended codegen
change in the shared module, the merge kernel or a main kernel fails here. The
case table is the contract of what ships: the named cases below, and one case for every
other main-kernel spec ``mla_decode_plan`` picks for H = 64 / 128 over the benchmark shapes (both
routes, uniform and ragged rows); levers beyond the shipped specs are deliberately not swept
(that would bless configurations nothing has run).

Re-record after an intended IR change, from a green state and with the diff
reviewed::

    python tests/test_mla_decode_golden.py --write
"""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

_GOLDEN = Path(__file__).resolve().parent / "golden" / "mla_decode_ir_sha256.json"
# This golden's name in the golden index, printed in its re-record command.
_GOLDEN_NAME = "mla_decode"
_SCHEMA = "mla_decode.ir_golden_sha256/v1"

# Pin the ``library/`` root ahead of everything on sys.path (see the prefill golden).
_LIB_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path and sys.path[0] != _LIB_ROOT:
    sys.path.insert(0, _LIB_ROOT)


def _shipped_specs():
    """Every distinct main-kernel spec ``mla_decode_plan`` picks for H = 64 / 128 over the benchmark grid
    (batch 1..2048, context 512..32768, uniform and ragged rows, both archs), by kernel name.
    """
    from dispatch.mla.decode import mla_decode_plan

    specs = {}
    for arch in ("gfx942", "gfx950"):
        for H in (64, 128):
            for B in (1, 8, 32, 100, 400, 2048):
                for L in (512, 2048, 8192, 32768):
                    for ratio in (None, 0.6, 0.25):
                        plan = mla_decode_plan(
                            arch,
                            H,
                            B,
                            L,
                            0,
                            mean_len=None if ratio is None else ratio * L,
                        )
                        specs[plan.spec.kernel_name()] = plan.spec
    return specs


def _cases():
    """``cid -> (arch, zero-arg builder)``."""
    from kernels.mla._mla_decode_common import MlaDecodeSpec
    from kernels.mla.mla_decode_gfx942 import build_mla_decode_fwd_gfx942
    from kernels.mla.mla_decode_gfx950 import build_mla_decode_fwd_gfx950
    from kernels.mla.mla_decode_merge import build_mla_decode_merge

    named = set()

    def main_gfx950(**kw):
        spec = MlaDecodeSpec(arch="gfx950", **kw)
        named.add(spec.kernel_name())
        return ("gfx950", lambda: build_mla_decode_fwd_gfx950(spec))

    def main_gfx942(**kw):
        spec = MlaDecodeSpec(arch="gfx942", **kw)
        named.add(spec.kernel_name())
        return ("gfx942", lambda: build_mla_decode_fwd_gfx942(spec))

    def dispatched(arch, num_heads):
        def build():
            from dispatch.mla import MLARequest, dispatch_mla

            result = dispatch_mla(
                MLARequest(
                    num_heads=num_heads,
                    total_q=8,
                    num_seqs=8,
                    max_seqlen_k=2048,
                    arch=arch,
                    d_nope=512,
                    d_rope=64,
                    d_v=512,
                    kv_lora_rank=512,
                    page_block_size=1,
                    # pinned: the split rule reads it, not the host device
                    num_cus=256,
                    num_kv_blocks=8 * 2048,
                    op="mla_decode_fwd",
                    absorbed_query=True,
                )
            )
            return result.candidate.built(result.spec, arch)

        return (arch, build)

    def merge(arch, num_heads, slot_waves=4, partial_dtype="f32"):
        return (
            arch,
            lambda: build_mla_decode_merge(
                arch,
                num_heads,
                "split",
                slot_waves=slot_waves,
                partial_dtype=partial_dtype,
            ),
        )

    def merge_streamk(arch, num_heads, partial_dtype="f32"):
        bn = MlaDecodeSpec(arch=arch, num_heads=num_heads).bn()
        return (
            arch,
            lambda: build_mla_decode_merge(
                arch, num_heads, "streamk", block_n=bn, partial_dtype=partial_dtype
            ),
        )

    cases = {}
    for arch in ("gfx942", "gfx950"):
        cases[f"mla_decode_merge/{arch}_h64"] = merge(arch, 64)
        cases[f"mla_decode_merge/{arch}_h128"] = merge(arch, 128)
        cases[f"mla_decode_merge/{arch}_h128_sw2"] = merge(arch, 128, 2)
    for arch in ("gfx942", "gfx950"):
        cases[f"mla_decode_merge/{arch}_h64_streamk"] = merge_streamk(arch, 64)
        cases[f"mla_decode_merge/{arch}_h128_streamk"] = merge_streamk(arch, 128)
        cases[f"mla_decode_merge/{arch}_h128_streamk_pbf16"] = merge_streamk(
            arch, 128, partial_dtype="bf16"
        )
        cases[f"mla_decode_merge/{arch}_h128_pbf16"] = merge(
            arch, 128, partial_dtype="bf16"
        )
    cases["mla_decode_fwd/gfx950_h64"] = main_gfx950(num_heads=64)
    cases["mla_decode_fwd/gfx950_h64_streamk"] = main_gfx950(
        num_heads=64, route="streamk"
    )
    cases["mla_decode_fwd/gfx950_h128_w8_streamk"] = main_gfx950(
        num_heads=128, waves=8, route="streamk"
    )
    cases["mla_decode_fwd/gfx950_h64_streamk_pbf16"] = main_gfx950(
        num_heads=64, route="streamk", partial_dtype="bf16"
    )
    cases["mla_decode_fwd/gfx942_h64_streamk"] = main_gfx942(
        num_heads=64, route="streamk"
    )
    cases["mla_decode_fwd/gfx942_h64_streamk_pbf16"] = main_gfx942(
        num_heads=64, route="streamk", partial_dtype="bf16"
    )
    cases["mla_decode_fwd/gfx942_h128_hpw32_streamk"] = main_gfx942(
        num_heads=128, heads_per_wave=32, route="streamk"
    )
    cases["mla_decode_fwd/gfx950_h128_hpw32"] = main_gfx950(
        num_heads=128, heads_per_wave=32
    )
    cases["mla_decode_fwd/gfx950_h128_hpw16"] = main_gfx950(num_heads=128)
    cases["mla_decode_fwd/gfx950_h128_s3"] = main_gfx950(
        num_heads=128, heads_per_wave=32, kv_slots=3
    )
    cases["mla_decode_fwd/gfx950_h64_pbf16"] = main_gfx950(
        num_heads=64, partial_dtype="bf16"
    )
    cases["mla_decode_fwd/gfx950_h128_hpw16_pbf16"] = main_gfx950(
        num_heads=128, partial_dtype="bf16"
    )
    cases["mla_decode_fwd/dispatch_gfx950_h128"] = dispatched("gfx950", 128)
    cases["mla_decode_fwd/gfx942_h64"] = main_gfx942(num_heads=64)
    cases["mla_decode_fwd/gfx942_h128_hpw32"] = main_gfx942(
        num_heads=128, heads_per_wave=32
    )
    cases["mla_decode_fwd/gfx942_h128_hpw16"] = main_gfx942(num_heads=128)
    cases["mla_decode_fwd/gfx942_h64_s2"] = main_gfx942(num_heads=64, kv_slots=2)
    cases["mla_decode_fwd/gfx942_h128_hpw32_pbf16"] = main_gfx942(
        num_heads=128, heads_per_wave=32, partial_dtype="bf16"
    )
    cases["mla_decode_fwd/dispatch_gfx942_h128"] = dispatched("gfx942", 128)
    # the rest of what the plan ships (lazy threshold, AGPR layout, kv_nt, bf16 partials, both routes)
    for name, spec in _shipped_specs().items():
        if name not in named:
            build = (
                build_mla_decode_fwd_gfx942
                if spec.arch == "gfx942"
                else build_mla_decode_fwd_gfx950
            )
            cases[f"mla_decode_fwd/shipped_{name}"] = (
                spec.arch,
                lambda build=build, spec=spec: build(spec),
            )
    return cases


@contextmanager
def _flavor_env(flavor):
    """Build under the flavor being lowered (admission may be flavor dependent)."""
    old = os.environ.get("ROCKE_LLVM_FLAVOR")
    os.environ["ROCKE_LLVM_FLAVOR"] = flavor
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = old


def _run(flavor):
    """One flavor's golden sub-document: ``{"cases": {cid: {sha256, bytes}}}``."""
    from rocke.core.ir_golden import lower_golden_case

    cases = {}
    for cid, (arch, build) in _cases().items():
        with _flavor_env(flavor):
            rec, _llvm = lower_golden_case(
                {"family": "mla_decode", "arch": arch, "build": build}, flavor
            )
        cases[cid] = rec
    return {"cases": cases}


def _build_doc():
    from rocke.core.ir_golden import GOLDEN_ALIASES, GOLDEN_PROFILE_FLAVORS

    return {
        "schema": _SCHEMA,
        "aliases": GOLDEN_ALIASES,
        "flavors": {fl: _run(fl) for fl in GOLDEN_PROFILE_FLAVORS},
    }


def _golden():
    import pytest

    if not _GOLDEN.exists():
        pytest.skip("MLA decode golden fixture missing; generate with --write")
    golden = json.loads(_GOLDEN.read_text())
    assert golden.get("schema") == _SCHEMA
    return golden


def test_mla_decode_golden_covers_every_case():
    """Every flavor hashes exactly the case table: a case added but never blessed
    (or a typo'd cid) fails here instead of pinning nothing."""
    from rocke.core.ir_golden import GOLDEN_FLAVORS, golden_subdocument

    golden = _golden()
    want = set(_cases())
    for flavor in GOLDEN_FLAVORS:
        sub = golden_subdocument(golden, flavor)
        assert sub is not None, flavor
        have = set(sub["cases"])
        assert have == want, (
            f"{flavor}: golden case set differs from the case table; "
            f"missing={sorted(want - have)} stale={sorted(have - want)}"
        )


def test_mla_decode_ir_matches_golden():
    from rocke.core.golden_file import rerecord_hint
    from rocke.core.ir_golden import check_golden

    _golden()
    drift = check_golden(_GOLDEN, _run)
    assert not drift, (
        "MLA decode IR drift vs golden:\n  "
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
        test_mla_decode_golden_covers_every_case()
        test_mla_decode_ir_matches_golden()
