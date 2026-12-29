# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-level contract tests for DSA top-k: the spec validator and the oracle.

Level 1 (host unit and contract) per TESTING.md 5.0.3, so these run on CPU with
no GPU and no comgr. A few lower a kernel to IR text through the Python engine
to assert on what is emitted, and none compiles or launches. They pin three
things the later stages build on:

* the validator's refusals and the launch gates, including the dense-fallback
  boundary, which a benchmark or a numeric test that forgot it would silently
  turn into a measurement of the wrong path;
* the order-preserving f32-to-uint32 key the radix passes consume, including
  the negative-zero normalisation that keeps equal scores producing equal keys;
* the oracle's own semantics (causal bound, ascending output, short-row count,
  sentinel fill, tie-break), because every later gate is stated against it, so
  an oracle that is wrong here is a gate that proves nothing later.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from builders.common.dsa.hostpack import (
    TOPK_SENTINEL,
    f32_to_sortable_u32,
    ref_topk_select,
)
from kernels.common.dsa_topk import (
    TOPK_BLOCK_SIZES,
    TOPK_KEY_BITS,
    TopkSpec,
    TopkTileSpec,
    dsa_topk_grid,
    dsa_topk_signature,
    is_valid_spec,
)

_ARCHES = ("gfx942", "gfx950")


def _spec(**over) -> TopkSpec:
    """A valid baseline spec, with any field (including tile knobs) overridden."""
    tile = TopkTileSpec(
        block_size=over.pop("block_size", 256),
        bits_per_pass=over.pop("bits_per_pass", 8),
    )
    fields = dict(seqlen_q=8, seqlen_k=1024, k=256, tile=tile)
    fields.update(over)
    return TopkSpec(**fields)


# --------------------------------------------------------------------------
# Spec and validator
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", _ARCHES)
def test_default_spec_is_valid(arch: str) -> None:
    ok, why = is_valid_spec(_spec(), arch=arch)
    assert ok, why


def test_unsupported_arch_is_refused() -> None:
    ok, why = is_valid_spec(_spec(), arch="gfx1151")
    assert not ok
    assert "gfx942/gfx950" in why


def test_the_validator_admits_the_dense_fallback_shape() -> None:
    """seqlen_k <= k is a valid shape for this kernel, just a pointless one.

    ``k_eff = smin(k, n_valid)`` makes it compute correctly: every candidate is
    selected. Refusing it here would put a routing opinion in the functional
    validator. Two other layers refuse it, for their own reasons: the
    dispatch candidate's DimRelation, because a request like this belongs on
    the dense path, and the manifest, because timing it would measure an
    identity. Both are tested where they live.
    """
    for seqlen_k, k in ((256, 256), (128, 256)):
        ok, why = is_valid_spec(_spec(seqlen_k=seqlen_k, k=k))
        assert ok, f"seqlen_k={seqlen_k} k={k} should be admitted: {why}"


@pytest.mark.parametrize(
    "over,needle",
    [
        (dict(k=0), "k must be positive"),
        (dict(seqlen_q=0), "must be positive"),
        (dict(dtype="bf16"), "unsupported score dtype"),
        (dict(block_size=100), "not a multiple of wave_size"),
        (dict(block_size=2048), "outside (0, 1024]"),
        (dict(bits_per_pass=7), f"must divide {TOPK_KEY_BITS}"),
        # Divides 32 and would lower, but nothing builds or runs it, so the
        # validator must not hand dispatch a tile no gate has seen.
        (dict(bits_per_pass=2), "NOT_YET_IMPLEMENTED: bits_per_pass 2"),
        # A multiple of wave_size but not in the built set: it clears the wave
        # check, which alone would admit it.
        (dict(block_size=192), "NOT_YET_IMPLEMENTED: block_size 192"),
        # A power of two and a wave multiple, so it would lower, but no golden
        # records it and no GPU case runs it.
        (dict(block_size=512), "NOT_YET_IMPLEMENTED: block_size 512"),
    ],
)
def test_validator_refusals(over: dict, needle: str) -> None:
    ok, why = is_valid_spec(_spec(**over))
    assert not ok
    assert needle in why


def test_bins_may_not_exceed_block_size() -> None:
    """The bin scan is single-block, so num_bins > block_size has no primitive."""
    ok, why = is_valid_spec(_spec(block_size=64, bits_per_pass=8))
    assert not ok
    assert "single-block" in why
    # Same digit width fits once the block is wide enough.
    ok, _ = is_valid_spec(_spec(block_size=256, bits_per_pass=8))
    assert ok


def test_i32_offset_overflow_is_refused() -> None:
    ok, why = is_valid_spec(_spec(seqlen_q=2**20, seqlen_k=2**12, k=2048))
    assert not ok
    assert "overflows the i32" in why


def test_runtime_shape_is_not_in_the_kernel_name() -> None:
    """One binary per (block_size, bits_per_pass) serves every shape and every k."""
    a = _spec(seqlen_q=8, seqlen_k=1024, k=256).kernel_name()
    b = _spec(seqlen_q=4096, seqlen_k=65536, k=2048).kernel_name()
    assert a == b
    assert _spec(bits_per_pass=4).kernel_name() != a


def test_lds_bytes_matches_the_pool_the_lowerer_emits() -> None:
    """Compare against the emitted pool, not against the same expression.

    Asserting ``lds_bytes()`` against a formula would re-derive what the
    method itself computes and could only pass. It would miss a buffer left out
    of the sum, such as the 2-slot broadcast scratch, and it would miss the
    16-byte alignment of the single ``addrspace(3)`` pool the lowerer emits,
    which is 8 bytes on every admitted tile. Reading the pool out of the IR is
    what gives the test somewhere independent to stand.
    """
    from rocke.helpers.compile import _lower_llvm_via_backend

    from kernels.common.dsa_topk import build_dsa_topk, topk_tile_space

    pool_re = re.compile(r"addrspace\(3\) global \[(\d+) x i8\]")
    for block, bits in topk_tile_space():
        spec = _spec(block_size=block, bits_per_pass=bits)
        ir = _lower_llvm_via_backend(
            build_dsa_topk(spec, arch="gfx942"),
            arch="gfx942",
            backend="python",
            spec=None,
        )
        pools = pool_re.findall(ir)
        assert len(pools) == 1, f"{block}/{bits}: expected one LDS pool, got {pools}"
        assert spec.lds_bytes() == int(pools[0]), (
            f"block_size={block} bits_per_pass={bits}: lds_bytes() reports "
            f"{spec.lds_bytes()} but the kernel reserves {pools[0]}"
        )
        # The whole point of the counting algorithm: a few KB, not the ~16 KB
        # per query a streaming best-of-k set would hold against the 64 KB cap.
        assert spec.lds_bytes() < 8 * 1024


def test_grid_is_one_workgroup_per_query_row() -> None:
    assert dsa_topk_grid(_spec(seqlen_q=37)) == (37, 1, 1)


def test_signature_carries_runtime_shape_and_k() -> None:
    sig = dsa_topk_signature(_spec())
    assert [p["name"] for p in sig] == [
        "scores",
        "topk_idx",
        "topk_count",
        "q_pos_base",
        "seqlen_q",
        "seqlen_k",
        "k",
    ]
    by_name = {p["name"]: p["type"] for p in sig}
    assert by_name["scores"] == "ptr<f32, global>"
    assert by_name["topk_idx"] == "ptr<i32, global>"
    assert by_name["topk_count"] == "ptr<i32, global>"
    # seqlen_q, seqlen_k and k ride in as scalars, which is what lets one binary
    # serve every shape and every k.
    for scalar in ("q_pos_base", "seqlen_q", "seqlen_k", "k"):
        assert by_name[scalar] == "i32", (scalar, by_name[scalar])


# --------------------------------------------------------------------------
# Launch-time gates
#
# These bound the three runtime kernel arguments and the causal base, the only
# inputs a launch can breach after the binary exists. Each boundary is pinned
# on both sides, because an off-by-one in a ceiling is invisible to a test that
# checks a single value.
# --------------------------------------------------------------------------


def test_causal_base_ceiling_is_tight_against_the_count_not_the_position() -> None:
    """``hi`` must bound ``q_pos_base + seqlen_q``, one tighter than the position.

    The kernel's candidate count is ``q_pos_base + q + 1``. A ceiling computed
    for ``q_pos_base + q`` lets the last row's count reach 2**31 and wrap. Both
    sides of the boundary are pinned, because an off-by-one that only moves the
    ceiling by one is invisible to a test that checks a single value.
    """
    from kernels.common.dsa_topk import validate_causal_base

    seqlen_q = 8
    hi = (2**31 - 1) - seqlen_q
    ok, _ = validate_causal_base(hi, seqlen_q)
    assert ok, "the largest base whose count still fits must be admitted"
    ok, why = validate_causal_base(hi + 1, seqlen_q)
    assert not ok, "one past the ceiling makes the last row's count wrap"
    assert "q_pos_base" in why
    # The ceiling for the last row's *position*, which is one looser than the
    # ceiling for its count and is the tempting bound to write. It must be
    # refused.
    assert not validate_causal_base((2**31 - 1) - (seqlen_q - 1), seqlen_q)[0]


def test_a_negative_causal_base_is_refused_unless_a_test_asks_for_it() -> None:
    from kernels.common.dsa_topk import validate_causal_base

    ok, why = validate_causal_base(-1, 8)
    assert not ok
    assert "out of range" in why
    # The device clamps it, and the escape exists so the clamp's own GPU test
    # can reach the device. The ceiling still applies through the escape.
    assert validate_causal_base(-4096, 8, allow_negative=True)[0]
    assert not validate_causal_base(2**31 - 1, 8, allow_negative=True)[0]


@pytest.mark.parametrize(
    "dims,needle",
    [
        # The score read index is q*seqlen_k + s, computed in i32 on device.
        ((2**20, 2**11, 64), "score-matrix offset"),
        ((0, 1024, 64), "must be positive"),
        ((8, 1024, 0), "k must be positive"),
    ],
)
def test_runtime_dim_gates_refuse_a_launch_shape(dims, needle) -> None:
    """``--shape`` can replace the shape the spec was validated against."""
    from kernels.common.dsa_topk import validate_runtime_dims

    ok, why = validate_runtime_dims(*dims)
    assert not ok, f"{dims} should be refused"
    assert needle in why, why


def test_the_topk_idx_offset_gate_is_live() -> None:
    """``seqlen_q * k`` can overflow on its own, and must be refused.

    The gate is not implied by the score-matrix one. This validator admits
    ``seqlen_k <= k``, so ``seqlen_q*k`` can exceed ``seqlen_q*seqlen_k``. If a
    ``seqlen_k > k`` refusal were ever added to this function, this gate would
    become unreachable and this test is what would say so.
    """
    from kernels.common.dsa_topk import validate_runtime_dims

    # seqlen_k <= k, which the validator admits, with a k wide enough that
    # the output offset overflows while the score offset does not.
    ok, why = validate_runtime_dims(2**20, 1024, 2**11)
    assert not ok
    assert "topk_idx offset" in why, why


def test_the_manifest_refuses_to_time_the_identity_shape() -> None:
    """The measurement guard, which lives in the harness and not the validator.

    ``seqlen_k <= k`` computes correctly, so the kernel validator admits it,
    but every candidate is selected and a run would time an identity. The
    harness is where that matters, so the refusal lives here and names the
    measurement rather than the routing.
    """
    from builders.common.dsa.topk_manifest import _validate_offsets

    with pytest.raises(ValueError, match="would time an identity"):
        _validate_offsets(8, 256, 256)
    _validate_offsets(8, 257, 256)


def test_the_manifest_raises_rather_than_returning_a_reason() -> None:
    """The two call styles must stay in step: the kernel returns, the manifest
    raises. A launch path that silently ignored a returned reason would be the
    same hole these gates exist to close."""
    from builders.common.dsa.topk_manifest import (
        _validate_offsets,
        _validate_q_pos_base,
    )

    with pytest.raises(ValueError, match="k must be positive"):
        _validate_offsets(8, 256, 0)
    with pytest.raises(ValueError, match="q_pos_base"):
        _validate_q_pos_base(-1, 8)
    with pytest.raises(ValueError, match="q_pos_base"):
        _validate_q_pos_base((2**31 - 1) - 7, 8)


def test_the_cap_precedes_the_add_in_the_emitted_ir() -> None:
    """The ordering the clamp's whole correctness argument rests on.

    ``q_pos_base + q + 1`` is ``add nsw``, so capping the *sum* leaves poison
    and only capping the *base* is sound. No launch can show that: the host
    and manifest validators refuse every base above the ceiling, even with the
    negative escape, so no numeric case reaches the overflow regime, and moving
    the cap after the add would pass all of them. The golden would catch it,
    but as an unexplained hash change rather than as this.

    So the ordering is asserted directly: the ``smin`` that caps the base must
    consume ``%q_pos_base`` itself, and both ``add nsw`` must consume the
    ``smin``'s result rather than the raw argument.
    """
    from rocke.helpers.compile import _lower_llvm_via_backend

    from kernels.common.dsa_topk import build_dsa_topk

    ir = _lower_llvm_via_backend(
        build_dsa_topk(_spec(), arch="gfx942"),
        arch="gfx942",
        backend="python",
        spec=None,
    )
    cap = re.search(r"(%\S+) = call i32 @llvm\.smin\.i32\(i32 %q_pos_base,", ir)
    assert cap, "no smin caps q_pos_base; the cap moved or was removed"
    capped = cap.group(1)
    add = re.search(rf"%\S+ = add nsw i32 {re.escape(capped)}, ", ir)
    assert add, (
        f"the first add does not consume {capped}; the cap does not precede "
        f"the add, so an out-of-range base makes the sum poison"
    )
    # And the raw argument must not reach an add at all.
    assert not re.search(
        r"add nsw i32 %q_pos_base,", ir
    ), "an add consumes q_pos_base directly, bypassing the cap"


def test_a_manifest_flag_must_be_a_json_boolean() -> None:
    """``bool("false")`` is ``True``, so a flag is type-checked, not coerced.

    A stringified flag would otherwise switch on a test-only mode, such as the
    negative causal base, in a manifest that reads as if it left it off.
    """
    from builders.common.dsa.topk_manifest import _flag

    with pytest.raises(ValueError, match="must be a JSON boolean"):
        _flag({"ties": "false"}, "ties")
    with pytest.raises(ValueError, match="must be a JSON boolean"):
        _flag({"inject_nan": 1}, "inject_nan")
    assert _flag({"ties": True}, "ties") is True
    assert _flag({}, "ties") is False


@pytest.mark.parametrize(
    "over,needle",
    [
        (dict(seqlen_k=1024.9), "seqlen_k must be an int"),
        (dict(k=True), "k must be an int"),
        (dict(block_size=256.0), "block_size must be an int"),
        (dict(bits_per_pass=8.0), "bits_per_pass must be an int"),
    ],
)
def test_a_directly_built_spec_is_type_checked(over, needle) -> None:
    """Dispatch refuses these, but a caller building a spec by hand bypasses it.

    Unchecked, ``block_size=256.0`` would pass every range comparison and then
    raise TypeError inside the builder, and ``bits_per_pass=8.0`` would die in
    ``1 << 8.0``.
    """
    ok, why = is_valid_spec(_spec(**over))
    assert not ok, f"{over} should be refused"
    assert needle in why, why


# --------------------------------------------------------------------------
# One negative test per guard.
#
# A guard no test fails without can be deleted silently. Each test below fails
# when its guard is removed, and the two guards that deliberately have no such
# test (the LDS budget gate and select's re-check of admits) say so in place.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args,needle",
    [
        ((" 5", 8), "q_pos_base must be an int"),
        ((1.9, 8), "q_pos_base must be an int"),
        ((True, 8), "q_pos_base must be an int"),
        ((0, 8.9), "seqlen_q must be an int"),
        ((0, "8"), "seqlen_q must be an int"),
    ],
)
def test_validate_causal_base_type_checks_both_arguments(args, needle) -> None:
    from kernels.common.dsa_topk import validate_causal_base

    ok, why = validate_causal_base(*args)
    assert not ok, f"{args} should be refused"
    assert needle in why, why


def test_the_lds_budget_gate_is_unreachable_with_the_admitted_tiles() -> None:
    """Dead today, kept, and pinned so it is not deleted as unused.

    The widest admitted tile reserves a few KB against a 64 KB cap, so no spec
    ``is_valid_spec`` admits can breach the budget. The gate becomes live again
    the moment ``TOPK_BLOCK_SIZES`` or ``TOPK_BITS_PER_PASS`` widens, which is
    exactly when nobody would be thinking about it.
    """
    from rocke.core.arch import ArchTarget

    from kernels.common.dsa_topk import topk_tile_space

    cap = ArchTarget.from_gfx("gfx942").lds_capacity_bytes
    worst = max(
        _spec(block_size=b, bits_per_pass=p).lds_bytes() for b, p in topk_tile_space()
    )
    assert worst < cap, (
        f"an admitted tile now reserves {worst} against a {cap} cap, so the "
        f"budget gate is live and needs a test that reaches it"
    )


def _manifest(**over) -> dict:
    base = dict(
        default_shape=[8, 1024, 256],
        threads_per_block=256,
        block_size=256,
        bits_per_pass=8,
        q_pos_base=4096,
        args_signature=[],
    )
    base.update(over)
    return base


@pytest.mark.parametrize(
    "over,needle",
    [
        (dict(q_pos_base="5"), "q_pos_base must be an int"),
        (dict(q_pos_base=1.9), "q_pos_base must be an int"),
        (dict(bits_per_pass=True), "bits_per_pass must be an int"),
        (dict(grid_pad=2.5), "grid_pad must be an int"),
    ],
)
def test_the_manifest_runner_type_checks_its_fields(over, needle) -> None:
    """``--shape`` and a hand-written manifest both reach the runner directly.

    ``int()`` alone let ``q_pos_base="5"`` launch as 5 while the oracle used
    the coerced value, so the exact-match gate graded a different problem than
    the manifest described.
    """
    from builders.common.dsa.topk_manifest import run_dsa_topk_manifest_problem

    with pytest.raises(ValueError, match=needle):
        run_dsa_topk_manifest_problem(_manifest(**over), None, verify=False)


def test_the_manifest_runner_refuses_an_unbuilt_tile() -> None:
    from builders.common.dsa.topk_manifest import run_dsa_topk_manifest_problem

    with pytest.raises(ValueError, match="not an admitted tile"):
        run_dsa_topk_manifest_problem(
            _manifest(threads_per_block=512, block_size=512), None, verify=False
        )


def test_the_manifest_runner_requires_bits_per_pass() -> None:
    """It is compiled into the binary and the traffic model counts passes with
    it, so a default would silently describe a different kernel."""
    from builders.common.dsa.topk_manifest import run_dsa_topk_manifest_problem

    m = _manifest()
    del m["bits_per_pass"]
    with pytest.raises(ValueError, match="missing bits_per_pass"):
        run_dsa_topk_manifest_problem(m, None, verify=False)


@pytest.mark.parametrize("pad", [-1, 65])
def test_grid_pad_is_bounded_on_both_sides(pad) -> None:
    """It sizes a host guard allocation of ``grid_pad * k`` int32, so an
    unbounded value is an out-of-memory rather than a refusal."""
    from builders.common.dsa.topk_manifest import run_dsa_topk_manifest_problem

    with pytest.raises(ValueError, match="grid_pad"):
        run_dsa_topk_manifest_problem(_manifest(grid_pad=pad), None, verify=False)


@pytest.mark.parametrize(
    "over,needle",
    [
        (dict(default_shape=[8, 1024.9, 256]), "seqlen_k must be an int"),
        (dict(default_shape=[8, 1024, True]), "k must be an int"),
        (dict(ties="false"), "must be a bool"),
        (dict(inject_nan=1), "must be a bool"),
    ],
)
def test_the_manifest_writer_type_checks_its_inputs(over, needle) -> None:
    from builders.common.dsa.topk_manifest import make_dsa_topk_manifest
    from kernels.common.dsa_topk import TopkSpec, dsa_topk_signature

    spec = TopkSpec(seqlen_q=8, seqlen_k=1024, k=256)
    kwargs = dict(
        artifact=None,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=4096,
    )
    kwargs.update(over)
    with pytest.raises(ValueError, match=needle):
        make_dsa_topk_manifest(**kwargs)


def test_a_numpy_int_manifest_still_serializes(monkeypatch) -> None:
    """The type gate admits numpy integers on purpose, and the extras are
    ``json.dumps``'d, where an ``np.int64`` raises. Dropping the ``int()``
    coercion along with coercion-as-validation was a narrowing the gate never
    intended.

    Asserted on the extras the writer builds, so the test does not need a
    compiled artifact to reach the claim.
    """
    import json

    from builders.common.dsa import topk_manifest as tm
    from kernels.common.dsa_topk import TopkSpec, dsa_topk_signature

    captured = {}

    def _fake(**kwargs):
        captured.update(kwargs)
        return {"extra": kwargs.get("extra", {})}

    monkeypatch.setattr(tm, "make_simple_op_manifest", _fake)
    spec = TopkSpec(seqlen_q=8, seqlen_k=1024, k=256)
    tm.make_dsa_topk_manifest(
        artifact=None,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=np.int64(4096),
        grid_pad=np.int32(2),
    )
    json.dumps(captured["extra"])


@pytest.mark.parametrize(
    "shape,needle",
    [
        ((8.5, 64, 4), "Q must be an int"),
        ((8, 64, True), "HI must be an int"),
    ],
)
def test_resolve_shape_type_checks_the_launched_dims(shape, needle) -> None:
    from builders.common.dsa.launch_common import resolve_shape

    with pytest.raises(ValueError, match=needle):
        resolve_shape({}, shape, kind="x", dims="Q, Sk, HI", default=(8, 64, 4))


def test_resolve_shape_falls_back_when_the_manifest_carries_no_shape() -> None:
    """A manifest without ``default_shape`` runs at the caller's default rather
    than raising, which the indexer's manifests rely on."""
    from builders.common.dsa.launch_common import resolve_shape

    got = resolve_shape({}, None, kind="x", dims="Q, Sk, HI", default=(8, 64, 4))
    assert got == (8, 64, 4)


def test_the_delta_table_count_matches_its_rows() -> None:
    """The count stated above the Delta table must equal its row count.

    The count is prose written beside the table, so adding a row without
    updating it goes unnoticed. Deriving the assertion from the file is what
    keeps the two in step.
    """
    from rocke.assets import dsl_docs_dir
    from rocke.tests.source_tree import require_dsl_docs

    # The installed tree ships no dsl_docs, so this skips there rather than
    # failing wherever installed rocKE tests run.
    require_dsl_docs()
    doc = (dsl_docs_dir() / "instances" / "dsa_topk.md").read_text()
    start = doc.index("## Delta from DESIGN.md")
    end = doc.index("\n## ", start + 5)
    section = doc[start:end]
    rows = [
        line
        for line in section.splitlines()
        if line.startswith("| ")
        and not line.startswith("|---")
        and "Spec says" not in line
    ]
    words = {
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
    }
    stated = next(
        (
            n
            for w, n in words.items()
            if f"departs from that spec in {w} ways" in section
        ),
        None,
    )
    assert stated is not None, "the Delta section no longer states a count"
    assert stated == len(rows), (
        f"the Delta section says {stated} departures but the table has "
        f"{len(rows)} rows"
    )


@pytest.mark.parametrize(
    "over,arch",
    [
        (dict(block_size=128), "gfx942"),
        (dict(block_size=512), "gfx942"),
        (dict(bits_per_pass=2), "gfx942"),
        (dict(block_size=64, bits_per_pass=8), "gfx942"),
        (dict(dtype="bf16"), "gfx942"),
        (dict(), "gfx90a"),
        (dict(block_size=256.0), "gfx942"),
        (dict(bits_per_pass=True), "gfx942"),
    ],
)
def test_the_builder_refuses_what_the_validator_refuses(over, arch) -> None:
    """The preflight and the validator must agree, asserted on the builder.

    ``test_a_directly_built_spec_is_type_checked`` reads ``is_valid_spec``'s
    return value, which says nothing about whether ``build_dsa_topk`` consults
    it. "The validator refuses it" and "the builder refuses it" are separate
    claims, and this pins the second: without the preflight a float tile field
    would die inside the builder with a ``TypeError`` instead.
    """
    from kernels.common.dsa_topk import build_dsa_topk

    spec = _spec(**over)
    ok, why = is_valid_spec(spec, arch=arch)
    assert not ok, f"{over} on {arch} should be refused by the validator"
    with pytest.raises(ValueError, match="invalid dsa_topk spec"):
        build_dsa_topk(spec, arch=arch)


def test_the_host_sentinel_is_the_kernel_constant() -> None:
    """One declaration, not two that happen to agree."""
    from builders.common.dsa import hostpack
    from kernels.common.dsa_topk import TOPK_SENTINEL

    assert hostpack.TOPK_SENTINEL is TOPK_SENTINEL


def test_a_malformed_default_shape_is_refused_by_both_layers() -> None:
    """Length, not just element types: a two-element default_shape is refused
    by resolve_shape, and so is a missing one with no fallback."""
    from builders.common.dsa.launch_common import resolve_shape

    with pytest.raises(ValueError, match="default_shape must be"):
        resolve_shape({"default_shape": [8, 64]}, None, kind="x", dims="Q, Sk, HI")
    with pytest.raises(ValueError, match="default_shape must be"):
        resolve_shape({}, None, kind="x", dims="Q, Sk, HI")


def test_the_manifest_writer_refuses_a_default_shape_of_the_wrong_length() -> None:
    from builders.common.dsa.topk_manifest import make_dsa_topk_manifest
    from kernels.common.dsa_topk import TopkSpec, dsa_topk_signature

    spec = TopkSpec(seqlen_q=8, seqlen_k=1024, k=256)
    with pytest.raises(ValueError, match="default_shape must be"):
        make_dsa_topk_manifest(
            artifact=None,
            spec=spec,
            args_signature=dsa_topk_signature(spec),
            q_pos_base=4096,
            default_shape=(8, 1024),
        )


# --------------------------------------------------------------------------
# Benchmark argument handling. It is a measurement tool rather than a shipped
# path, but its guards exist to stop a run quietly measuring something other
# than what the header says, so they are pinned like any other.
# --------------------------------------------------------------------------


def _bench_parser():
    import argparse

    from benchmarks.common.dsa.bench_common import add_arch_argument

    ap = argparse.ArgumentParser()
    add_arch_argument(ap)
    ap.add_argument("--reps", type=int, default=3)
    return ap


def test_the_benchmark_rejects_reps_below_one() -> None:
    """Rejected, not coerced to 1: the header prints the value given, so a
    coerced run would report a rep count it did not use."""
    from benchmarks.common.dsa import benchmark_topk

    with pytest.raises(SystemExit):
        benchmark_topk.main(["--reps", "0", "--arch", "gfx942"])


def test_resolve_arch_keeps_an_explicit_flag_and_errors_without_a_device() -> None:
    """Both branches: an explicit --arch must not be overwritten by the probe,
    and a probe that finds nothing must fail loudly rather than pass None on to
    compile_kernel."""
    from benchmarks.common.dsa import bench_common

    ap = _bench_parser()
    ns = ap.parse_args(["--arch", "gfx950"])
    bench_common.resolve_arch(ap, ns)
    assert ns.arch == "gfx950", "an explicit --arch must survive the probe"

    ns = ap.parse_args([])
    assert ns.arch is None
    import rocke.runtime.hip_module as hip

    saved = hip.get_device_arch
    try:
        hip.get_device_arch = lambda _i: None
        with pytest.raises(SystemExit):
            bench_common.resolve_arch(ap, ns)
    finally:
        hip.get_device_arch = saved


def test_the_benchmark_refuses_a_device_it_does_not_serve() -> None:
    """argparse checks an explicit --arch against choices, but the device probe
    fills it in unchecked, so an unserved part would reach compile_kernel."""
    from benchmarks.common.dsa import benchmark_topk

    import rocke.runtime.hip_module as hip

    saved = hip.get_device_arch
    try:
        hip.get_device_arch = lambda _i: "gfx1151"
        with pytest.raises(SystemExit):
            benchmark_topk.main([])
    finally:
        hip.get_device_arch = saved


_I32_MAX = 2**31 - 1


def _headroom_dims(dim: str, value: int) -> tuple:
    # seqlen_q stays 1 so neither offset product can be the gate that fires.
    return (1, value, 64) if dim == "seqlen_k" else (1, 4096, value)


@pytest.mark.parametrize("block", TOPK_BLOCK_SIZES)
@pytest.mark.parametrize("dim", ["seqlen_k", "k"])
def test_loop_headroom_is_bounded_by_the_block_it_is_given(block, dim) -> None:
    """Both loops step by block_size with ``add nsw``, so both bounds need it.

    The radix and compaction loops walk to ``seqlen_k`` and the tail fill walks
    to ``k``, and the induction variable overshoots its bound by up to one
    block before the compare ends the loop. Both sides of the boundary are
    pinned, and at every admitted block size: at the widest block the bound
    coincides with the default, so only a narrower block shows that the
    argument is honoured rather than ignored.
    """
    from kernels.common.dsa_topk import validate_runtime_dims

    refused = _I32_MAX - block + 1
    admitted = _I32_MAX - block
    ok, why = validate_runtime_dims(*_headroom_dims(dim, refused), block)
    assert not ok, f"{dim}={refused} must be refused at block {block}"
    assert f"block_size {block} of headroom" in why, why
    ok, why = validate_runtime_dims(*_headroom_dims(dim, admitted), block)
    assert ok, f"{dim}={admitted} must be admitted at block {block}: {why}"


@pytest.mark.parametrize("block,bits", [(64, 4), (256, 8)])
def test_is_valid_spec_forwards_its_tile_to_the_headroom_bound(block, bits) -> None:
    """A narrow tile admits a ``seqlen_k`` the default (widest) block refuses,
    so this passes only if ``is_valid_spec`` hands its own block_size on."""
    admitted = _spec(
        seqlen_q=1,
        seqlen_k=_I32_MAX - block,
        k=64,
        block_size=block,
        bits_per_pass=bits,
    )
    ok, why = is_valid_spec(admitted)
    assert ok, why
    refused = _spec(
        seqlen_q=1,
        seqlen_k=_I32_MAX - block + 1,
        k=64,
        block_size=block,
        bits_per_pass=bits,
    )
    ok, why = is_valid_spec(refused)
    assert not ok
    assert f"block_size {block} of headroom" in why, why


def test_the_manifest_forwards_the_launched_tile_to_the_headroom_bound(
    monkeypatch,
) -> None:
    """All three manifest sites: the helper, the writer and the runner.

    Each is exercised at block 64 with a ``seqlen_k`` the default block would
    refuse, so a site that drops the argument fails here. The runner allocates
    the score matrix once validation passes, which at this size is several GiB,
    so ``make_scores`` is replaced by a sentinel that proves validation was
    passed without doing the allocation.
    """
    from builders.common.dsa import topk_manifest as tm
    from kernels.common.dsa_topk import TopkSpec, TopkTileSpec, dsa_topk_signature

    block, bits = 64, 4
    sk_ok, sk_bad = _I32_MAX - block, _I32_MAX - block + 1

    tm._validate_offsets(1, sk_ok, 64, block)
    with pytest.raises(ValueError, match=f"block_size {block} of headroom"):
        tm._validate_offsets(1, sk_bad, 64, block)

    spec = TopkSpec(
        seqlen_q=1,
        seqlen_k=sk_ok,
        k=64,
        tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
    )
    monkeypatch.setattr(tm, "make_simple_op_manifest", lambda **kw: kw)
    tm.make_dsa_topk_manifest(
        artifact=None,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=0,
        default_shape=(1, sk_ok, 64),
    )
    with pytest.raises(ValueError, match=f"block_size {block} of headroom"):
        tm.make_dsa_topk_manifest(
            artifact=None,
            spec=spec,
            args_signature=dsa_topk_signature(spec),
            q_pos_base=0,
            default_shape=(1, sk_bad, 64),
        )

    class _ValidationPassed(Exception):
        pass

    def _stop(*_a, **_k):
        raise _ValidationPassed

    monkeypatch.setattr(tm, "make_scores", _stop)
    manifest = _manifest(
        default_shape=[1, sk_ok, 64],
        threads_per_block=block,
        block_size=block,
        bits_per_pass=bits,
        q_pos_base=0,
    )
    with pytest.raises(_ValidationPassed):
        tm.run_dsa_topk_manifest_problem(manifest, None, verify=False)
    with pytest.raises(ValueError, match=f"block_size {block} of headroom"):
        tm.run_dsa_topk_manifest_problem(manifest, (1, sk_bad, 64), verify=False)


@pytest.mark.parametrize(
    "over,needle",
    [
        # Each is the half of a compound condition that no other case reaches:
        # the positivity check pairs seqlen_q with seqlen_k, the block range
        # pairs 0 with 1024, and the digit width pairs 0 with "divides 32".
        (dict(seqlen_k=0), "must be positive"),
        (dict(block_size=0), "outside (0, 1024]"),
        (dict(bits_per_pass=0), f"must divide {TOPK_KEY_BITS}"),
    ],
)
def test_each_half_of_a_compound_refusal_is_reachable(over, needle) -> None:
    ok, why = is_valid_spec(_spec(**over))
    assert not ok, f"{over} should be refused"
    assert needle in why, why


def test_an_all_zero_shape_means_the_manifest_default() -> None:
    """The remote CLI passes ``(0, 0, 0)`` for an omitted ``--shape`` rather
    than omitting the key, so that sentinel must resolve to the default and not
    be launched as three zero dimensions."""
    from builders.common.dsa.launch_common import resolve_shape

    got = resolve_shape(
        {"default_shape": [8, 1024, 64]}, (0, 0, 0), kind="x", dims="Q, Sk, k"
    )
    assert got == (8, 1024, 64)


# --------------------------------------------------------------------------
# The order-preserving key
# --------------------------------------------------------------------------


def test_key_mapping_is_order_preserving() -> None:
    vals = np.array(
        [-3.0e38, -1e10, -1.5, -1.0, -1e-30, 0.0, 1e-30, 1.0, 1.5, 1e10, 3.0e38],
        dtype=np.float32,
    )
    keys = f32_to_sortable_u32(vals)
    assert np.all(np.diff(keys.astype(np.int64)) > 0), keys


def test_key_mapping_normalises_negative_zero() -> None:
    """-0.0 and +0.0 are numerically equal, so they must map to the same key."""
    keys = f32_to_sortable_u32(np.array([-0.0, 0.0], dtype=np.float32))
    assert keys[0] == keys[1]


def test_a_positive_nan_is_caught_by_the_exact_match_gate() -> None:
    """NaN is out of contract, and a positive one makes the two sides differ.

    The key ranks a positive NaN above every real score (it is the kernel's own
    mapping), while the oracle sorts on the floats, where numpy puts NaN last.
    That disagreement is what makes a positive NaN reaching this stage fail the
    exact-match gate instead of passing silently. See the companion test below
    for the half this does not cover.
    """
    keys = f32_to_sortable_u32(np.array([np.nan, 3.4e38, -3.4e38], dtype=np.float32))
    assert keys[0] > keys[1] > keys[2], keys

    scores = np.array([[1.0, np.nan, 3.0, 2.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=4)
    assert cnt[0] == 2
    # The oracle takes 3.0 and 2.0 and leaves the NaN; the kernel's key would
    # have taken the NaN first.
    assert np.array_equal(idx[0], np.array([2, 3], dtype=np.int32))


def test_a_negative_nan_slips_through_the_exact_match_gate() -> None:
    """The known blind spot, pinned so nobody claims this stage detects NaN.

    A negative NaN takes the key mapping's sign-bit-set branch, so every bit is
    inverted and it ranks *below* every real score. The oracle ranks any NaN
    last as well. The two therefore agree, the gate passes, and the row quietly
    drops a key it should have weighed. Scores being finite is the caller's
    contract to keep, not something this kernel enforces.

    This test documents the gap rather than closing it. Closing it would mean an
    ``fcmp uno`` per score in the innermost loop, which the f32 numerics doc
    reserves for a kernel that must keep or reject NaN by contract. If that
    changes, this test is the one to invert.
    """
    keys = f32_to_sortable_u32(
        np.array([np.nan, 3.4e38, -3.4e38, -np.nan], dtype=np.float32)
    )
    # Positive NaN ranks highest, negative NaN ranks lowest, both outside the
    # range of any real score.
    assert keys[0] > keys[1] > keys[2] > keys[3], keys

    scores = np.array([[1.0, -np.nan, 3.0, 2.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=4)
    # Same answer the kernel's key order gives, which is why it is silent.
    assert cnt[0] == 2
    assert np.array_equal(idx[0], np.array([2, 3], dtype=np.int32))


def test_oracle_floors_a_bound_before_the_sequence_start() -> None:
    """A negative ``q_pos_base`` leaves a row with no candidates, not a negative
    count. The kernel floors the same way, so ``topk_count`` can never be read
    downstream as a negative gather length."""
    scores = np.zeros((3, 16), dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 4, q_pos_base=-8)
    assert np.all(cnt == 0)
    assert np.all(idx == TOPK_SENTINEL)


def test_the_emitted_key_normalises_negative_zero() -> None:
    """Tie the host mirror to the device, which the key tests above do not.

    Every other test of the key mapping runs ``hostpack.f32_to_sortable_u32``,
    a numpy mirror of ``emit_sortable_key``. Deleting the negative-zero
    normalisation from the *kernel* therefore left all host tests green and
    moved only a golden hash, which reports an unexplained drift rather than
    this. The GPU signed-zero case covers it, but only where a GPU exists.

    So the emitted IR is checked for the normalisation itself: the raw bits
    compared against ``0x80000000`` and selected to zero, before the sign test
    that picks the flip mask. The mirror is checked against the same constants,
    so the two cannot drift apart silently.
    """
    from rocke.helpers.compile import _lower_llvm_via_backend

    from kernels.common.dsa_topk import build_dsa_topk

    ir = _lower_llvm_via_backend(
        build_dsa_topk(_spec(), arch="gfx942"),
        arch="gfx942",
        backend="python",
        spec=None,
    )
    sign_bit = -(2**31)  # 0x80000000 printed as a signed i32 constant
    eq = re.search(rf"(%\S+) = icmp eq i32 (%\S+), {sign_bit}\b", ir)
    assert eq, (
        "no comparison against the sign bit in the emitted key; the "
        "negative-zero normalisation is gone and -0.0 would outrank +0.0"
    )
    cond, raw = eq.group(1), eq.group(2)
    sel = re.search(
        rf"%\S+ = select i1 {re.escape(cond)}, i32 0, i32 {re.escape(raw)}", ir
    )
    assert sel, "the sign-bit comparison does not select the raw bits to zero"

    # The mirror must agree, on the same two values the kernel distinguishes.
    keys = f32_to_sortable_u32(np.array([-0.0, 0.0], dtype=np.float32))
    assert keys[0] == keys[1]


def test_key_mapping_matches_a_sort_on_random_data() -> None:
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(4096).astype(np.float32) * 1e3
    by_float = np.argsort(vals, kind="stable")
    by_key = np.argsort(f32_to_sortable_u32(vals), kind="stable")
    assert np.array_equal(by_float, by_key)


# --------------------------------------------------------------------------
# The oracle
# --------------------------------------------------------------------------


def test_oracle_matches_argsort_without_causal_masking() -> None:
    rng = np.random.default_rng(1)
    seqlen_q, seqlen_k, k = 4, 512, 64
    scores = rng.standard_normal((seqlen_q, seqlen_k)).astype(np.float32)
    # q_pos_base past the key length makes every key visible to every row.
    idx, cnt = ref_topk_select(scores, k, q_pos_base=seqlen_k)
    assert np.all(cnt == k)
    for q in range(seqlen_q):
        expect = np.sort(np.argsort(-scores[q], kind="stable")[:k])
        assert np.array_equal(idx[q], expect.astype(np.int32))


def test_oracle_output_is_sorted_ascending() -> None:
    rng = np.random.default_rng(2)
    scores = rng.standard_normal((6, 256)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, 32, q_pos_base=256)
    for q in range(idx.shape[0]):
        real = idx[q, : cnt[q]]
        assert np.all(np.diff(real) > 0), real


def test_oracle_respects_the_causal_bound() -> None:
    """Row t may only select keys at or before position q_pos_base + t."""
    rng = np.random.default_rng(3)
    seqlen_q, seqlen_k, k = 8, 64, 4
    scores = rng.standard_normal((seqlen_q, seqlen_k)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, k, q_pos_base=0)
    for q in range(seqlen_q):
        assert np.all(idx[q, : cnt[q]] <= q)


def test_oracle_short_rows_report_a_short_count_and_sentinel_fill() -> None:
    """Early rows have fewer than k valid keys, so they select all of them."""
    rng = np.random.default_rng(4)
    k = 8
    scores = rng.standard_normal((6, 64)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, k, q_pos_base=0)
    for q in range(6):
        visible = min(k, q + 1)
        assert cnt[q] == visible
        # Everything visible is selected, in order.
        expect = np.arange(visible, dtype=np.int32)
        assert np.array_equal(idx[q, : cnt[q]], expect)
        assert np.all(idx[q, cnt[q] :] == TOPK_SENTINEL)


def test_oracle_breaks_ties_toward_the_lower_position() -> None:
    """All-equal scores: the selection is the first k positions, in order."""
    scores = np.zeros((1, 32), dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 5, q_pos_base=32)
    assert cnt[0] == 5
    assert np.array_equal(idx[0], np.arange(5, dtype=np.int32))


def test_oracle_tie_at_the_boundary_admits_the_earlier_key() -> None:
    """Two keys tie exactly at the k-th slot; the earlier position wins."""
    scores = np.array([[5.0, 1.0, 3.0, 1.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 3, q_pos_base=4)
    assert cnt[0] == 3
    # 5.0 at 0 and 3.0 at 2 are unambiguous; the 1.0 tie picks position 1.
    assert np.array_equal(idx[0], np.array([0, 1, 2], dtype=np.int32))


def test_oracle_never_selects_a_masked_future_key() -> None:
    """A sentinel-scored key is ranked last even though the bound already hides it."""
    from builders.common.dsa.hostpack import NEG_INF_SCORE

    scores = np.full((1, 8), NEG_INF_SCORE, dtype=np.float32)
    scores[0, 3] = 1.0
    scores[0, 6] = 2.0
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=8)
    assert cnt[0] == 2
    assert np.array_equal(idx[0], np.array([3, 6], dtype=np.int32))
