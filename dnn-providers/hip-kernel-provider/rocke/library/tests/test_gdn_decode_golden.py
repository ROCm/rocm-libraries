# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR stability test for the GDN decode kernel.

Hashes the lowered IR for a fixed set of specs and compares against a recorded
fixture. This catches a class of change nothing else does: a refactor of the
emitter that alters the generated code *without* making it wrong. The numeric
test would still pass, because the kernel is still correct -- just different.

The two checks are complementary, not redundant:

* the numeric test catches a kernel that is **wrong**, but not one that merely
  **changed**;
* this test catches a kernel that **changed**, but says nothing about whether
  either version is correct.

A failure here is not automatically a bug. It is a claim that the emitted code
moved, and it demands an answer: intended, or not? When intended, re-record in
the same change so the diff states it out loud::

    python3 library/tests/test_gdn_decode_golden.py --write

Lowering needs no GPU and no comgr, so this runs anywhere.
"""

from __future__ import annotations

import dataclasses as dc
import functools
import hashlib
import json
import sys
from pathlib import Path

_GOLDEN = (
    Path(__file__).resolve().parent / "golden" / "gdn_decode_gfx950_ir_sha256.json"
)
# This golden's name in the golden index, printed in its re-record command.
_GOLDEN_NAME = "gdn_decode"
_ARCH = "gfx950"

# Pin the library root ahead of everything on sys.path so that running this file
# directly does not let tests/dispatch/ shadow the real library/dispatch package.
_LIB_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path and sys.path[0] != _LIB_ROOT:
    sys.path.insert(0, _LIB_ROOT)


@functools.cache
def _cases():
    """case id -> zero-arg builder returning a KernelDef. Built once per process:
    listing the knob cases lowers each knob's spec pair.

    Covers the default spec, the reference path, every legal registered
    tile's base configuration (every knob at its default) for both gate
    kinds, so a change to any tile is visible, and the configuration ``auto``
    dispatches for every case (``auto_*``), so a change to a shipped default
    is too. Knobs are hashed by the ``knob_*`` cases: one per knob on each
    path it changes, plus the knob combinations that share LDS
    (``knob_conv_once_norm_gate_once``, ``knob_out_lds_norm_gate_once_kda``,
    ``knob_out_lds_2rounds_cv_rn_ngo``). Hashing every (tile x knob)
    configuration is a scope choice not made here: the other combinations are
    covered on device, by the knob suite (every knob on every configured tile
    and together) and the pinned-dispatch suite, not by IR hashes.
    """
    from dispatch.gdn import (
        GdnDecodeRequest,
        dispatch_gdn_decode,
        dispatch_gdn_decode_bases,
    )
    from kernels.gfx950.gdn_decode import GdnDecodeSpec, build_gdn_decode

    def build(**overrides):
        spec = dc.replace(GdnDecodeSpec(), **overrides)
        fn = lambda: build_gdn_decode(spec, arch=_ARCH)  # noqa: E731
        fn.spec = spec
        return fn

    cases = {
        "default": build(),
        "simple": build(simple=True),
        "no_l2norm": build(use_qk_l2norm=False),
        # KDA gate kind. Pinned for the same reason the GDN cases are: the
        # per-channel gate is emitted code, and a refactor that changed it
        # without breaking it would pass every other test in the tree.
        "kda_default": build(gate_kind="kda"),
        "kda_simple": build(gate_kind="kda", simple=True),
        "kda_raw_gate": build(gate_kind="kda", fuse_gate=False),
        # f32 recurrent state, on both emitters and both gate kinds. Only the
        # state loads and stores differ from the 16-bit twins above.
        "default_stf32": build(state_dtype="f32"),
        "simple_stf32": build(simple=True, state_dtype="f32"),
        "kda_default_stf32": build(gate_kind="kda", state_dtype="f32"),
        "kda_simple_stf32": build(gate_kind="kda", simple=True, state_dtype="f32"),
    }
    # Fused conv1d / gated-RMSNorm modes, each flag alone and both, per gate
    # kind and state width, at one explicit BPV=1 tile.
    fused_tile = dict(
        num_k_heads=16,
        num_v_heads=16,
        num_warps=4,
        warp_threads_k=16,
        blocks_per_v_dim=1,
    )
    for gate in ("gdn", "kda"):
        for state_dtype in ("bf16", "f32"):
            for conv, norm in ((True, False), (False, True), (True, True)):
                tag = ("_cv" if conv else "") + ("_rn" if norm else "")
                cases[f"fused_{gate}_st{state_dtype}{tag}"] = build(
                    **fused_tile,
                    gate_kind=gate,
                    state_dtype=state_dtype,
                    fuse_conv=conv,
                    fuse_out_norm=norm,
                )
        # The conv state, the packed row and the out gate carry the I/O dtype,
        # so f16 I/O is its own load/store path; f16 state is the third state
        # width. Both flags on covers every fused access.
        for dtype, state_dtype in (("bf16", "f16"), ("f16", "f16"), ("f16", "f32")):
            io = "" if dtype == "bf16" else f"_io{dtype}"
            cases[f"fused_{gate}{io}_st{state_dtype}_cv_rn"] = build(
                **fused_tile,
                gate_kind=gate,
                dtype=dtype,
                state_dtype=state_dtype,
                fuse_conv=True,
                fuse_out_norm=True,
            )
    # One wave: no cross-wave LDS reduction and no barrier before the tap shift.
    cases["fused_kda_stf32_cv_rn_w1"] = build(
        **{**fused_tile, "num_warps": 1},
        gate_kind="kda",
        state_dtype="f32",
        fuse_conv=True,
        fuse_out_norm=True,
    )
    # Performance knobs, one flag-on case each at a tile where it changes the
    # code, plus the fused-knob combinations. Every knob-off case above keeps
    # its hash: the knobs default to the code emitted before they existed.
    fused_bpv1 = dict(
        num_k_heads=16,
        num_v_heads=16,
        num_warps=4,
        warp_threads_k=16,
        blocks_per_v_dim=1,
    )
    cases.update(
        {
            "knob_state_load_hint": build(state_load_hint="streaming"),
            "knob_state_store_hint": build(state_store_hint="streaming"),
            "knob_dpp_reduce": build(dpp_reduce=True),
            "knob_xcd_remap": build(xcd_remap=True),
            "knob_stream_rows": build(stream_rows=True),
            "knob_interleave_cols_stf32": build(
                state_dtype="f32", interleave_cols=True
            ),
            "knob_waves_per_eu": build(waves_per_eu=4),
            "knob_conv_once": build(**fused_bpv1, fuse_conv=True, conv_once=True),
            "knob_conv_once_kda_stf32": build(
                **fused_bpv1,
                gate_kind="kda",
                state_dtype="f32",
                fuse_conv=True,
                conv_once=True,
            ),
            "knob_conv_once_norm_gate_once": build(
                **fused_bpv1,
                fuse_conv=True,
                fuse_out_norm=True,
                conv_once=True,
                norm_gate_once=True,
            ),
            "knob_out_lds": build(**fused_bpv1, fuse_out_norm=True, out_lds=True),
            "knob_out_lds_norm_gate_once_kda": build(
                **fused_bpv1,
                gate_kind="kda",
                fuse_conv=True,
                fuse_out_norm=True,
                conv_once=True,
                norm_gate_once=True,
                out_lds=True,
            ),
            "knob_state_saddr": build(state_saddr=True),
            "knob_state_saddr_interleave_cols_stf32": build(
                state_dtype="f32", interleave_cols=True, state_saddr=True
            ),
        }
    )
    # one wave: out_lds adds its own LDS barrier (no cross-wave reduction)
    cases["knob_out_lds_w1"] = build(
        **{**fused_bpv1, "num_warps": 1}, fuse_out_norm=True, out_lds=True
    )
    # one wave with conv_once at WTK 8: it loads first (auto_late_row_inputs)
    cases["knob_conv_once_kda_stf32_cv_rn_w1k8"] = build(
        **{**fused_bpv1, "num_warps": 1, "warp_threads_k": 8},
        gate_kind="kda",
        state_dtype="f32",
        fuse_conv=True,
        fuse_out_norm=True,
        conv_once=True,
    )
    # Every knob on every path it changes (below), at other head dims, and
    # each forced row_loads order next to the auto kernel it replaces.
    named = {fn.spec.kernel_name() for fn in cases.values()}
    for cid, overrides in [
        *_knob_class_cases(),
        *_knob_head_dim_cases(),
        *_row_loads_cases(),
    ]:
        fn = build(**overrides)
        if fn.spec.kernel_name() not in named:
            named.add(fn.spec.kernel_name())
            cases[cid] = fn
    # GDN tiles keep their pre-registry case ids (``registered_<spec_id>``);
    # KDA tiles are registered in the same tile space, so each gets its own
    # (``registered_kda_<tile>``).
    for gate_kind in ("gdn", "kda"):
        request = GdnDecodeRequest(batch=16, arch=_ARCH, gate_kind=gate_kind)
        for result in dispatch_gdn_decode_bases(request):
            cases[f"registered_{result.candidate.spec_id}"] = (
                lambda spec=result.spec.kernel_spec: build_gdn_decode(spec, arch=_ARCH)
            )
    # What ``auto`` dispatches per case (gate kind x plain / conv + norm x
    # state width; f16 runs the bf16 row on its own state type), and the row
    # less the knobs a one-flag request cannot read (conv only, norm only,
    # and norm only at GQA heads, the one fused mode open to Hk != Hv).
    modes = {"plain": (False, False, 16), "cv_rn": (True, True, 16)}
    one_flag = {"cv": (True, False, 16), "rn": (False, True, 16)}
    one_flag["rn_gqa"] = (False, True, 32)
    for gate_kind in ("gdn", "kda"):
        for mode, (conv, norm, heads_v) in {**modes, **one_flag}.items():
            states = ("bf16", "f16", "f32") if mode in modes else ("bf16", "f32")
            for state_dtype in states:
                result = dispatch_gdn_decode(
                    GdnDecodeRequest(
                        batch=16,
                        arch=_ARCH,
                        gate_kind=gate_kind,
                        num_k_heads=16,
                        num_v_heads=heads_v,
                        state_dtype=state_dtype,
                        fuse_conv=conv,
                        fuse_out_norm=norm,
                    )
                )
                cases[f"auto_{gate_kind}_{mode}_st{state_dtype}"] = (
                    lambda spec=result.spec.kernel_spec: build_gdn_decode(
                        spec, arch=_ARCH
                    )
                )
    return cases


# knob -> the overrides that switch it on (norm_gate_once needs conv_once)
_KNOB_ON = {
    "state_load_hint": dict(state_load_hint="streaming"),
    "state_store_hint": dict(state_store_hint="streaming"),
    "dpp_reduce": dict(dpp_reduce=True),
    "xcd_remap": dict(xcd_remap=True),
    "stream_rows": dict(stream_rows=True),
    "interleave_cols": dict(interleave_cols=True),
    "conv_once": dict(conv_once=True),
    "norm_gate_once": dict(conv_once=True, norm_gate_once=True),
    "out_lds": dict(out_lds=True),
    "state_saddr": dict(state_saddr=True),
    "waves_per_eu": dict(waves_per_eu=4),
}
_CV_RN = dict(fuse_conv=True, fuse_out_norm=True)
# The fused paths each knob runs on: every fusion mode a fused-only knob
# accepts (and out_lds over norm_gate_once's LDS products), interleave_cols
# with and without conv_once's LDS operands; any other knob on both fusions.
_FUSED_PATHS = {
    "conv_once": {"cv": dict(fuse_conv=True), "cv_rn": _CV_RN},
    "out_lds": {
        "rn": dict(fuse_out_norm=True),
        "cv_rn": _CV_RN,
        "cv_rn_ngo": dict(_CV_RN, conv_once=True, norm_gate_once=True),
    },
    "interleave_cols": {"cv_rn": _CV_RN, "cv_rn_co": dict(_CV_RN, conv_once=True)},
}


@functools.lru_cache(maxsize=None)
def _ir_modulo_name(spec):
    """The spec's llvm20 IR with its kernel name replaced by ``K``."""
    from kernels.gfx950.gdn_decode import build_gdn_decode
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    llvm = _lower_kernel_to_llvm_python(
        build_gdn_decode(spec, arch=_ARCH), arch=_ARCH, llvm_flavor="llvm20"
    )
    return llvm.replace(spec.kernel_name(), "K")


def _knob_changes_code(overrides, knob):
    """True if dispatch admits the knob-on spec and it emits code other than
    the knob-off kernel. The IR is compared with the kernel name normalized out,
    and the name must follow it: a knob that changes nothing here keeps the
    name (one name per distinct kernel), and a predicate that names a knob
    whose emitter adds nothing fails here instead of pinning a renamed copy
    of the knob-off kernel."""
    from dispatch.gdn.rules import is_dispatchable_spec
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    spec = dc.replace(GdnDecodeSpec(), **overrides)
    off = dc.replace(spec, **{knob: GdnDecodeSpec.__dataclass_fields__[knob].default})
    if not is_dispatchable_spec(spec, arch=_ARCH)[0]:
        return False
    same_ir = _ir_modulo_name(spec) == _ir_modulo_name(off)
    same_name = spec.kernel_name() == off.kernel_name()
    assert same_ir is same_name, (
        f"{knob} on {overrides}: IR {'un' if same_ir else ''}changed but name "
        f"{'un' if same_name else ''}changed ({spec.kernel_name()})"
    )
    return not same_ir


def _knob_class_cases():
    """Every knob alone on every path where it changes code: gate kind x
    state dtype x reference / warp-tiled / fused (default heads, the default
    tile and the fused (4,16,1) tile)."""
    fused_tile = dict(
        num_k_heads=16,
        num_v_heads=16,
        num_warps=4,
        warp_threads_k=16,
        blocks_per_v_dim=1,
    )
    for knob, on in _KNOB_ON.items():
        paths = {"simple": dict(simple=True), "plain": {}}
        for tag, fused in _FUSED_PATHS.get(knob, {"cv_rn": _CV_RN}).items():
            paths[f"fused_{tag}"] = dict(fused_tile, **fused)
        for gate in ("gdn", "kda"):
            for state_dtype in ("bf16", "f32"):
                for tag, path in paths.items():
                    ov = dict(path, **on, gate_kind=gate, state_dtype=state_dtype)
                    if _knob_changes_code(ov, knob):
                        yield f"knob_{knob}_{gate}_st{state_dtype}_{tag}", ov


def _knob_head_dim_cases():
    """Every knob at DK = DV = 64 and 256 (KDA, f32 state: every per-column
    operand and every knob applies), warp-tiled and fused; and out_lds at
    DV = 256 / 512 (4 / 8 rows per storing lane) and with two store rounds
    (DV / 8 storing lanes > one wave)."""
    tiles = {
        64: ((2, 8, 2), (2, 8, 1)),
        256: ((2, 16, 8), (8, 16, 1)),
    }
    kda32 = dict(gate_kind="kda", state_dtype="f32")
    for d, ((pw, pk, pb), (fw, fk, fb)) in tiles.items():
        dims = dict(kda32, head_k_dim=d, head_v_dim=d)
        plain = dict(dims, num_warps=pw, warp_threads_k=pk, blocks_per_v_dim=pb)
        fused = dict(
            dims,
            **_CV_RN,
            num_k_heads=16,
            num_v_heads=16,
            num_warps=fw,
            warp_threads_k=fk,
            blocks_per_v_dim=fb,
        )
        for knob, on in _KNOB_ON.items():
            for tag, path in (("plain", plain), ("fused_cv_rn", fused)):
                ov = dict(path, **on)
                if _knob_changes_code(ov, knob):
                    yield f"knob_{knob}_dk{d}dv{d}_{tag}", ov
    for dv, (nw, wtk) in ((256, (8, 16)), (512, (16, 16))):
        tile = dict(
            kda32,
            head_v_dim=dv,
            num_k_heads=16,
            num_v_heads=16,
            num_warps=nw,
            warp_threads_k=wtk,
            blocks_per_v_dim=1,
            out_lds=True,
        )
        yield f"knob_out_lds_dv{dv}_rn", dict(tile, fuse_out_norm=True)
        yield f"knob_out_lds_dv{dv}_cv_rn_ngo", dict(
            tile, **_CV_RN, conv_once=True, norm_gate_once=True
        )
    rounds = dict(
        kda32,
        head_k_dim=8,
        head_v_dim=576,
        num_k_heads=4,
        num_v_heads=4,
        num_warps=1,
        warp_threads_k=1,
        blocks_per_v_dim=1,
        out_lds=True,
    )
    yield "knob_out_lds_2rounds_rn", dict(rounds, fuse_out_norm=True)
    yield "knob_out_lds_2rounds_cv_rn_ngo", dict(
        rounds, **_CV_RN, conv_once=True, norm_gate_once=True
    )


def _row_loads_cases():
    """``row_loads`` on single-wave ``fuse_conv`` tiles (Hk == Hv == 16, one
    workgroup per head), per gate kind and state dtype: ``"late"`` where
    ``auto`` loads first (``conv_once`` at WTK 4 / 8), ``"first"`` where it
    loads late (no ``conv_once``, WTK 8 / 16; ``conv_once`` under a
    ``waves_per_eu`` floor); per gate kind also at DK = DV = 64 and with an
    f16 state. Each is followed by its auto counterpart (an existing kernel
    name is not hashed twice). At DK = DV = 256 dispatch admits only auto
    with ``stream_rows`` on one wave (the state fits one row at a time), so
    that kernel is hashed alone."""
    one_wave = dict(num_k_heads=16, num_v_heads=16, num_warps=1, blocks_per_v_dim=1)
    for gate in ("gdn", "kda"):
        for st in ("bf16", "f32"):
            kind = dict(one_wave, gate_kind=gate, state_dtype=st, **_CV_RN)
            pairs = [
                (
                    f"late_{gate}_st{st}_cv_rn_co_w1k{wtk}",
                    "late",
                    dict(kind, warp_threads_k=wtk, conv_once=True),
                )
                for wtk in (4, 8)
            ] + [
                (
                    f"first_{gate}_st{st}_cv_rn_w1k{wtk}",
                    "first",
                    dict(kind, warp_threads_k=wtk),
                )
                for wtk in (8, 16)
            ]
            for tag, order, ov in pairs:
                yield f"knob_row_loads_{tag}", dict(ov, row_loads=order)
                yield f"knob_row_loads_auto_{tag.split('_', 1)[1]}", ov
    kda32 = dict(one_wave, gate_kind="kda", state_dtype="f32", warp_threads_k=8)
    # conv only (no norm inputs to move), and conv_once under a floor
    yield "knob_row_loads_late_kda_stf32_cv_co_w1k8", dict(
        kda32, fuse_conv=True, conv_once=True, row_loads="late"
    )
    # (a floor of 1: under 4 the state loaded first does not fit one wave)
    yield "knob_row_loads_first_kda_stf32_cv_rn_co_wpe1_w1k8", dict(
        kda32, **_CV_RN, conv_once=True, waves_per_eu=1, row_loads="first"
    )
    # Per gate kind, at DK = DV = 64 (auto loads late there, so "first") and
    # with an f16 state (both orders, as at DK = DV = 128), each next to its
    # auto counterpart; at DK = DV = 256 (WTK 32 exists only from there) auto
    # streaming the rows.
    for gate in ("gdn", "kda"):
        kind = dict(one_wave, gate_kind=gate, **_CV_RN)
        d64 = dict(kind, head_k_dim=64, head_v_dim=64)
        f16 = dict(kind, dtype="f16", state_dtype="f16")
        yield f"knob_row_loads_auto_{gate}_dk256_cv_rn_sr_w1k32", dict(
            kind, head_k_dim=256, head_v_dim=256, warp_threads_k=32, stream_rows=True
        )
        for tag, order, ov in (
            (
                f"first_{gate}_dk64_cv_rn_co_w1k8",
                "first",
                dict(d64, warp_threads_k=8, conv_once=True),
            ),
            (
                f"late_{gate}_f16_cv_rn_co_w1k4",
                "late",
                dict(f16, warp_threads_k=4, conv_once=True),
            ),
            (f"first_{gate}_f16_cv_rn_w1k16", "first", dict(f16, warp_threads_k=16)),
        ):
            yield f"knob_row_loads_{tag}", dict(ov, row_loads=order)
            yield f"knob_row_loads_auto_{tag.split('_', 1)[1]}", ov


def _current_flavor():
    from rocke.core.lower_llvm import _resolve_llvm_flavor

    return _resolve_llvm_flavor()


def _sha_of(kernel, flavor):
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    llvm = _lower_kernel_to_llvm_python(kernel, arch=_ARCH, llvm_flavor=flavor)
    data = llvm.encode("utf-8")
    return hashlib.sha256(data).hexdigest(), len(data)


def _run_flavors(flavors, failures=None, owns_case=None):
    """Each flavor's golden sub-document. Every case (or every case whose id
    ``owns_case`` accepts) is built once and lowered at each flavor. A build or
    lowering error propagates with its traceback, unless ``failures`` is a
    list: then the case is left out and the error appended."""
    cases = {flavor: {} for flavor in flavors}
    for cid, build in _cases().items():
        if owns_case is not None and not owns_case(cid):
            continue
        try:
            kernel = build()
            records = {flavor: _sha_of(kernel, flavor) for flavor in flavors}
        except Exception as exc:
            if failures is None:
                raise
            failures.append(f"{cid}: {exc}")
            continue
        for flavor, (sha, nbytes) in records.items():
            cases[flavor][cid] = {"sha256": sha, "bytes": nbytes}
    return {flavor: {"cases": by_id} for flavor, by_id in cases.items()}


def _build_doc():
    from rocke.core.ir_golden import GOLDEN_ALIASES, GOLDEN_PROFILE_FLAVORS

    failures = []
    doc = {
        "schema": "gdn_decode_gfx950.ir_golden_sha256/v1",
        "aliases": GOLDEN_ALIASES,
        "flavors": _run_flavors(GOLDEN_PROFILE_FLAVORS, failures),
    }
    if failures:
        raise RuntimeError(
            "refusing to write golden fixture with lowering failures:\n  "
            + "\n  ".join(failures)
        )
    return doc


#: The cases dealt by id into this many chunks (``rocke.tests.ci_shard.shard_of``),
#: one test each, so their lowering spreads over CI shards and workers.
CHECK_CHUNKS = 4


def case_in_chunk(case_id: str, chunk: int) -> bool:
    """Whether the case ``case_id`` is in chunk ``chunk`` of the check: the
    chunk its id is dealt to over ``CHECK_CHUNKS`` chunks."""
    from rocke.tests.ci_shard import shard_of

    return shard_of(case_id, CHECK_CHUNKS) == chunk


def pytest_generate_tests(metafunc):
    # One test per chunk of the cases. A hook rather than a decorator keeps
    # pytest out of the --write script path.
    if "chunk" in metafunc.fixturenames:
        import pytest

        cost = pytest.mark.rocke_shard_cost(5)
        metafunc.parametrize(
            "chunk", [pytest.param(chunk, marks=cost) for chunk in range(CHECK_CHUNKS)]
        )


def test_gdn_decode_ir_matches_golden(chunk):
    """The cases of one chunk lower to their golden hashes at every flavor, and
    the golden holds no other case of the chunk."""
    import pytest
    from rocke.core.golden_file import rerecord_hint
    from rocke.core.ir_golden import GOLDEN_FLAVORS, check_golden

    if not _GOLDEN.exists():
        pytest.skip("gdn_decode golden fixture missing; generate with --write")
    golden = json.loads(_GOLDEN.read_text())
    # An entry without a hash would otherwise surface as a sha mismatch; name it.
    unrecorded = [
        f"{flavor}/{cid}: no sha256 recorded ({entry})"
        for flavor, sub in golden.get("flavors", {}).items()
        for cid, entry in sub.get("cases", {}).items()
        if not entry.get("sha256")
    ]
    assert not unrecorded, "\n  ".join(unrecorded)

    def owns_case(case_id: str) -> bool:
        return case_in_chunk(case_id, chunk)

    # Every flavor in LLVM_FLAVORS, from any host, so a datalayout or intrinsic
    # change for a flavor this host does not run still fails here. GOLDEN_FLAVORS
    # are the flavors check_golden compares when given none.
    runs = _run_flavors(GOLDEN_FLAVORS, owns_case=owns_case)
    drift = check_golden(_GOLDEN, runs.__getitem__, owns_case=owns_case)
    assert not drift, (
        "gdn_decode IR drift vs golden:\n  "
        + "\n  ".join(drift)
        + "\n"
        + rerecord_hint(_GOLDEN_NAME)
    )


def test_every_shipped_configuration_is_recorded():
    """A new registered tile or ``auto`` configuration must arrive with a golden
    entry, not silently uncovered."""
    import pytest
    from rocke.core.ir_golden import GOLDEN_FLAVORS, golden_subdocument

    if not _GOLDEN.exists():
        pytest.skip("gdn_decode golden fixture missing; generate with --write")
    golden = json.loads(_GOLDEN.read_text())
    # A lane with no direct or aliased profile document leaves every
    # configuration unrecorded.
    missing = sorted(
        f"{flavor}/{cid}"
        for flavor in GOLDEN_FLAVORS
        for cid in _cases()
        if not (golden_subdocument(golden, flavor) or {})
        .get("cases", {})
        .get(cid, {})
        .get("sha256")
    )
    assert not missing, f"configurations without a SHA-256: {missing}"


def test_golden_ir_check_rejects_entry_without_sha256(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object()})
    fixture = tmp_path / "gdn_decode_gfx950_ir_sha256.json"
    fixture.write_text(
        json.dumps(
            {
                "flavors": {
                    _current_flavor(): {
                        "cases": {
                            cid: {"error": "synthetic lowering failure"}
                            for cid in _cases()
                        }
                    }
                }
            }
        )
    )
    monkeypatch.setattr(sys.modules[__name__], "_GOLDEN", fixture)

    with pytest.raises(AssertionError, match="no sha256 recorded"):
        test_gdn_decode_ir_matches_golden(chunk=0)


def test_config_coverage_rejects_entry_without_sha256(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object()})
    fixture = tmp_path / "gdn_decode_gfx950_ir_sha256.json"
    fixture.write_text(
        json.dumps(
            {
                "flavors": {
                    _current_flavor(): {
                        "cases": {
                            cid: {"error": "synthetic lowering failure"}
                            for cid in _cases()
                        }
                    }
                }
            }
        )
    )
    monkeypatch.setattr(sys.modules[__name__], "_GOLDEN", fixture)

    with pytest.raises(AssertionError, match="without a SHA-256"):
        test_every_shipped_configuration_is_recorded()


def test_build_doc_refuses_lowering_failure(monkeypatch):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object})

    def fail_lowering(*_):
        raise RuntimeError("synthetic lowering failure")

    monkeypatch.setattr(sys.modules[__name__], "_sha_of", fail_lowering)

    with pytest.raises(RuntimeError, match="refusing to write"):
        _build_doc()


def test_gate_kind_actually_moves_the_ir():
    """A mutation check: the golden gate must be able to detect this change.

    "Golden untouched" only means something if the golden *could* have moved.
    Flipping gate_kind changes emitted code, so it must change both the IR hash
    and the kernel name -- otherwise the KDA cases above are pinning nothing and
    two different kernels would share one compile-cache entry.
    """
    import dataclasses as _dc

    from kernels.gfx950.gdn_decode import GdnDecodeSpec, build_gdn_decode

    flavor = _current_flavor()
    gdn = GdnDecodeSpec()
    kda = _dc.replace(gdn, gate_kind="kda")

    gdn_sha, _ = _sha_of(build_gdn_decode(gdn, arch=_ARCH), flavor)
    kda_sha, _ = _sha_of(build_gdn_decode(kda, arch=_ARCH), flavor)

    assert gdn_sha != kda_sha, "gate_kind did not change the emitted IR"
    assert gdn.kernel_name() != kda.kernel_name(), "gate_kind did not change the name"


def test_gdn_cases_carry_no_kda_marker():
    """Every pre-existing GDN entry must stay a GDN entry.

    Guards the additive claim from the fixture side: if a GDN case id ever
    starts resolving to a KDA spec, the "GDN goldens unchanged" evidence is
    quietly measuring the wrong kernel.

    KDA appears in an id two ways -- as a prefix for the hand-written cases
    (``kda_default``) and as an infix for the registered ones
    (``registered_kda_nw4_wtk16_bpv4``, whose spec id carries the gate kind)
    -- so the split is on containment, not prefix.
    """
    from kernels.gfx950.gdn_decode import GdnDecodeSpec

    assert GdnDecodeSpec().gate_kind == "gdn"
    ids = list(_cases())
    gdn_ids = [cid for cid in ids if "kda" not in cid]
    kda_ids = [cid for cid in ids if "kda" in cid]

    # The original GDN set: default, simple, no_l2norm + one per registered GDN tile.
    assert len(gdn_ids) >= 7, f"expected the original GDN case set, got {gdn_ids}"
    assert kda_ids, "the KDA gate kind is unpinned"
    assert not set(gdn_ids) & set(kda_ids)


if __name__ == "__main__":
    if "--write" in sys.argv:
        from rocke.core.golden_file import write_golden_json

        write_golden_json(_GOLDEN, _build_doc())
        print(f"wrote {_GOLDEN}")
    else:
        for chunk in range(CHECK_CHUNKS):
            test_gdn_decode_ir_matches_golden(chunk)
        test_every_shipped_configuration_is_recorded()
