# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU lane for the chunkwise KDA family (``kernels/gfx950/kda_chunkwise.py``).

Covers the three specs' admission rules and takes each builder through comgr,
asserting the emitted code object fits the resource budget. No GPU: the
numeric contract lives in ``test_kda_chunkwise_gfx950_numeric.py``.

The rejection cases are the interesting half. Each one encodes a structural
assumption the emitted IR depends on -- a lane mapping, an ``ds_read_b128``
alignment contract, or an occupancy target -- so a spec that violates one must
be refused rather than silently miscompiled or quietly slow.
"""

from __future__ import annotations

import dataclasses
import math
import re

import pytest
from rocke.tests.comgr import compile_kernel_or_skip

from kernels.gfx950.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
    build_kda_chunk_fused,
    build_kda_chunk_prep,
    build_kda_chunk_scan,
    is_valid_fused_spec,
    is_valid_scan_spec,
    is_valid_spec,
    kda_chunk_fused_spec_to_dict,
    kda_chunk_prep_spec_to_dict,
    kda_chunk_scan_spec_to_dict,
)

ARCH = "gfx950"


def test_gdn_fused_l2norm_requires_head_k_128():
    """The fused q/k l2norm reduces a fixed 16-lane x 8 = 128-element row, so the
    validator must reject non-128 head_k for that mode and admit head_k==128."""
    import dataclasses as dc

    bad = KdaChunkPrepSpec(
        head_k=64,
        tile=KdaTileSpec(chunk=32, block_size=128),
        raw_inputs=True,
        fuse_qk_l2norm=True,
        fuse_gate=True,
        fuse_beta_sigmoid=True,
        has_dt_bias=True,
        gate_kind="gdn",
    )
    ok, why = is_valid_spec(bad, arch=ARCH)
    assert not ok and "head_k == 128" in why
    good = dc.replace(bad, head_k=128, tile=KdaTileSpec(chunk=32, block_size=256))
    ok2, why2 = is_valid_spec(good, arch=ARCH)
    assert ok2, why2


def _tile(**kw) -> KdaTileSpec:
    return KdaTileSpec(**kw)


class TestPrepSpec:
    def test_default_is_admitted(self):
        ok, why = is_valid_spec(KdaChunkPrepSpec(), arch=ARCH)
        assert ok, why

    def test_raw_default_off_matches_prepared_name(self):
        base = KdaChunkPrepSpec().kernel_name()
        assert "raw" not in base

    def test_raw_fusion_requires_raw_inputs(self):
        bad = KdaChunkPrepSpec(fuse_gate=True)
        ok, why = is_valid_spec(bad, arch=ARCH)
        assert not ok
        assert "raw_inputs" in why

    def test_raw_aligned_contract_is_admitted(self):
        spec = KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
        )
        ok, why = is_valid_spec(spec, arch=ARCH)
        assert ok, why
        assert "raw" in spec.kernel_name()
        assert spec.kernel_name() != KdaChunkPrepSpec().kernel_name()

    def test_lds_within_half_budget(self):
        """The prep kernel's whole optimization story is 2 workgroups per CU."""
        assert KdaChunkPrepSpec().lds_bytes() <= 160 * 1024 // 2

    @pytest.mark.parametrize(
        "kw,needle",
        [
            # C is the M and N extent of every C x C product, so it is pinned to
            # the atom rather than free.
            (dict(chunk=64), "atom"),
            # A thread owns one (half-chunk, channel) column of the cumsum.
            (dict(block_size=128), "block_size"),
            # Odd rows of a bf16 C x C tile would land off a 16 B boundary and
            # silently break the rank update's ds_read_b128 alignment.
            (dict(pad_cb=4), "8"),
            # A block step writes back its own rows out of a contiguous run of 8
            # accumulator slots.
            (dict(solve_block=4), "8"),
            (dict(solve_block=12), "divide"),
        ],
    )
    def test_rejections(self, kw, needle):
        ok, why = is_valid_spec(KdaChunkPrepSpec(tile=_tile(**kw)), arch=ARCH)
        assert not ok, f"{kw} should be rejected"
        assert needle in why, f"{kw}: unhelpful reason {why!r}"

    def test_unsupported_arch_and_dtype(self):
        assert not is_valid_spec(KdaChunkPrepSpec(), arch="gfx942")[0]
        assert not is_valid_spec(KdaChunkPrepSpec(dtype="fp16"), arch=ARCH)[0]

    def test_builds_and_fits(self):
        spec = KdaChunkPrepSpec()
        art = compile_kernel_or_skip(build_kda_chunk_prep(spec), arch=ARCH)
        assert art.hsaco_bytes > 0

    def test_invalid_spec_raises(self):
        with pytest.raises(ValueError, match="invalid kda_chunk_prep spec"):
            build_kda_chunk_prep(KdaChunkPrepSpec(tile=_tile(chunk=64)))


class TestFusedSpec:
    def test_default_is_admitted(self):
        ok, why = is_valid_fused_spec(KdaChunkFusedSpec(), arch=ARCH)
        assert ok, why

    def test_c32_16x16_inner_panels_are_admitted(self):
        tile = _tile(block_size=512, scan_atom_m=16, tile_atom_m=16)
        spec = KdaChunkFusedSpec(tile=tile)
        ok, why = is_valid_fused_spec(spec, arch=ARCH)
        assert ok, why
        assert "ta16" in spec.kernel_name()

    def test_c16_padded_atom_schedule_is_admitted(self):
        tile = _tile(
            chunk=16,
            block_size=512,
            pad_cb=16,
            tile_atom_m=16,
            scan_atom_m=16,
        )
        spec = KdaChunkFusedSpec(tile=tile)
        ok, why = is_valid_fused_spec(spec, arch=ARCH)
        assert ok, why
        assert spec.lds_bytes() == 87_104

        # K=32 consumes 16 real chunk columns plus 16 explicit zero columns.
        bad = KdaChunkFusedSpec(
            tile=_tile(
                chunk=16,
                block_size=512,
                pad_cb=8,
                tile_atom_m=16,
                scan_atom_m=16,
            )
        )
        ok, why = is_valid_fused_spec(bad, arch=ARCH)
        assert not ok
        assert "zero pad" in why

    def test_unknown_tile_atom_is_rejected(self):
        ok, why = is_valid_spec(KdaChunkPrepSpec(tile=_tile(tile_atom_m=24)), arch=ARCH)
        assert not ok
        assert "tile_atom_m" in why

    def test_head_v_must_match_wave_count(self):
        """Each wave owns one atom-row band of the state and nothing else.

        That single rule partitions all five products in the scan body, which is
        what keeps the state in registers with no cross-wave reduction, so a
        ``head_v`` the waves do not cover exactly has no valid emission.
        """
        ok, why = is_valid_fused_spec(KdaChunkFusedSpec(head_v=64), arch=ARCH)
        assert not ok
        assert "head_v" in why

    def test_overlay_budget_and_prefetch_exclusion(self):
        """The explicit pool aliases only buffers with disjoint lifetimes.

        Barrier-free input prefetch deliberately writes the staging tiles while
        the scan is live, so combining it with that aliasing would corrupt the
        state mirror/residual. Keep the invalid combination out of codegen.
        """
        tile = KdaTileSpec()
        bad = KdaChunkFusedSpec(tile=tile, overlay_lds=True)
        ok, why = is_valid_fused_spec(bad, arch=ARCH)
        assert not ok
        assert "prefetch_inputs=False" in why

        overlay = KdaChunkFusedSpec(tile=tile, prefetch_inputs=False, overlay_lds=True)
        ok, why = is_valid_fused_spec(overlay, arch=ARCH)
        assert ok, why
        assert overlay.lds_bytes() == 88_704
        assert (
            overlay.lds_bytes()
            < KdaChunkFusedSpec(tile=tile, prefetch_inputs=False).lds_bytes()
        )

    def test_builds_and_fits(self):
        art = compile_kernel_or_skip(
            build_kda_chunk_fused(KdaChunkFusedSpec()), arch=ARCH
        )
        assert art.hsaco_bytes > 0


class TestScanSpec:
    def test_default_is_admitted(self):
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(), arch=ARCH)
        assert ok, why

    @pytest.mark.parametrize(
        "value_splits,block,scan_atom_m",
        [(1, 256, 0), (2, 128, 0), (4, 64, 0), (8, 64, 16)],
    )
    def test_value_split_geometries(self, value_splits, block, scan_atom_m):
        tile = KdaTileSpec(chunk=32, block_size=block, scan_atom_m=scan_atom_m)
        spec = KdaChunkScanSpec(
            tile=tile, value_splits=value_splits, token_major_io=True
        )
        ok, why = is_valid_scan_spec(spec, arch=ARCH)
        assert ok, why
        if value_splits != 1:
            assert f"vs{value_splits}" in spec.kernel_name()

    def test_token_major_flag_reaches_name(self):
        spec = KdaChunkScanSpec(token_major_io=True)
        assert "tm" in spec.kernel_name()

    def test_raw_prep_preserves_scan_tile_knobs(self):
        from builders.gfx950.kda.kda_chunk_split import prep_spec_of

        tile = KdaTileSpec(
            block_size=64,
            pad_dk=16,
            pad_c=8,
            pad_cb=16,
            solve_block=16,
            tile_atom_m=16,
            scan_atom_m=16,
            waves_per_eu=2,
        )
        spec = KdaChunkScanSpec(tile=tile)
        prep = prep_spec_of(spec, raw=True)

        assert prep.tile.block_size == 256
        for field in (
            "pad_dk",
            "pad_c",
            "pad_cb",
            "solve_block",
            "tile_atom_m",
            "scan_atom_m",
            "waves_per_eu",
        ):
            assert getattr(prep.tile, field) == getattr(tile, field)

    def test_lds_leaves_room_for_two_workgroups(self):
        """The split path only earns back its tile traffic at 2 WG/CU.

        The scan is a latency-bound chain of small matmuls; at one workgroup per
        CU there is no second workgroup to cover it. So the occupancy target is a
        spec-level rejection rule here, not a tuning note.
        """
        spec = KdaChunkScanSpec()
        assert spec.lds_bytes() <= 160 * 1024 // spec.min_occupancy
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(min_occupancy=3), arch=ARCH)
        assert not ok
        assert "workgroups per CU" in why

    @pytest.mark.parametrize("min_occupancy", [0, -1])
    def test_non_positive_min_occupancy_rejected(self, min_occupancy):
        ok, why = is_valid_scan_spec(
            KdaChunkScanSpec(min_occupancy=min_occupancy), arch=ARCH
        )
        assert not ok
        assert "min_occupancy" in why and "positive" in why

    def test_head_v_must_match_wave_count(self):
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(head_v=64), arch=ARCH)
        assert not ok
        assert "head_v" in why or "v slice" in why

    def test_staging_tiles_must_fit_whole_workgroup_passes(self):
        spec = KdaChunkScanSpec(head_k=96)
        ok, why = is_valid_scan_spec(spec, arch=ARCH)
        assert not ok
        assert "slots" in why

    def test_dec_tile_must_fit_one_guarded_pass(self):
        spec = KdaChunkScanSpec(head_k=2048)
        ok, why = is_valid_scan_spec(spec, arch=ARCH)
        assert not ok
        assert "dec tile" in why

    def test_staging_alignment_rejections(self):
        """Staging is ds_write_b128 throughout, so both pitches stay 8-aligned."""
        for kw in (dict(pad_dk=4), dict(pad_cb=4)):
            ok, why = is_valid_scan_spec(KdaChunkScanSpec(tile=_tile(**kw)), arch=ARCH)
            assert not ok, kw
            assert "8" in why

    def test_builds_and_fits(self):
        art = compile_kernel_or_skip(
            build_kda_chunk_scan(KdaChunkScanSpec()), arch=ARCH
        )
        assert art.hsaco_bytes > 0


class TestSpecNaming:
    def test_names_are_distinct_and_carry_the_shape(self):
        names = {
            KdaChunkPrepSpec().kernel_name(),
            KdaChunkFusedSpec().kernel_name(),
            KdaChunkScanSpec().kernel_name(),
        }
        assert len(names) == 3
        for n in names:
            assert "dk128" in n and "dv128" in n and "c32" in n

    def test_off_default_knobs_reach_the_name(self):
        """Two specs that emit different code must not share a cache key."""
        a = KdaChunkPrepSpec().kernel_name()
        b = KdaChunkPrepSpec(tile=_tile(solve_block=32)).kernel_name()
        assert a != b
        c = KdaChunkPrepSpec(tile=_tile(pad_cb=16)).kernel_name()
        assert a != c
        assert "pcb16" in c

        scan = KdaChunkScanSpec()
        scan_h0 = KdaChunkScanSpec(has_initial_state=True, store_final_state=False)
        assert scan.kernel_name() != scan_h0.kernel_name()
        assert "h0" in scan_h0.kernel_name()
        assert "noht" in scan_h0.kernel_name()

        fused = KdaChunkFusedSpec()
        fused_h0 = KdaChunkFusedSpec(
            has_initial_state=True,
            store_final_state=False,
            prefetch_inputs=False,
            overlay_lds=True,
            tile=_tile(
                block_size=512,
                pad_dk=16,
                pad_cb=16,
                tile_atom_m=16,
                scan_atom_m=16,
                solve_block=32,
                waves_per_eu=2,
            ),
        )
        assert fused.kernel_name() != fused_h0.kernel_name()
        for needle in (
            "h0",
            "noht",
            "nopf",
            "ovl",
            "sb32",
            "p16x4",
            "ta16",
            "wpe2",
        ):
            assert needle in fused_h0.kernel_name()


class TestGdnFlags:
    def test_default_prep_kernel_name_unchanged(self):
        # Byte-identity name guard: the default (KDA) spec name must not shift.
        assert (
            KdaChunkPrepSpec().kernel_name()
            == "rocke_kda_chunk_prep_dk128_dv128_bf16_c32_b256_sb8"
        )

    def test_default_flags_are_kda_mha(self):
        s = KdaChunkPrepSpec()
        assert s.gate_kind == "kda" and s.kv_group == 1

    def test_gdn_prep_kernel_name_has_suffix(self):
        spec = KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_gate=True,
            fuse_qk_l2norm=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
            gate_kind="gdn",
            kv_group=2,
        )
        name = spec.kernel_name()
        assert "gdn" in name and "g2" in name

    def _gdn(self, **over):
        base = dict(
            raw_inputs=True,
            fuse_gate=True,
            fuse_qk_l2norm=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
            gate_kind="gdn",
        )
        base.update(over)
        return KdaChunkPrepSpec(**base)

    def test_gdn_requires_all_fuses(self):
        ok, why = is_valid_spec(
            KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, gate_kind="gdn"),
            arch=ARCH,
        )
        assert not ok and "fuse_qk_l2norm" in why

    def test_gdn_valid_when_all_fuses_on(self):
        ok, why = is_valid_spec(self._gdn(), arch=ARCH)
        assert ok, why

    def test_kda_gqa_rejected_in_v1(self):
        ok, why = is_valid_spec(KdaChunkPrepSpec(kv_group=2), arch=ARCH)
        assert not ok and "kv_group" in why

    def test_bad_gate_kind_rejected(self):
        ok, why = is_valid_spec(KdaChunkPrepSpec(gate_kind="banana"), arch=ARCH)
        assert not ok and "gate_kind" in why


def test_g_ptr_signature_matches_the_single_source():
    """The declared g_ptr type must track ``g_elem_dtype``, not a second copy.

    The emitter's pointer type and the manifest string used to be two copies of
    one predicate 1200 lines apart. A mismatch makes the HIP/C++ backend index
    at the wrong stride, and LLVM opaque pointers hide it -- the IR text cannot
    reveal the divergence, which is exactly why this asserts at the manifest
    boundary instead. Both sites now derive from the helper.
    """
    import dataclasses

    from kernels.gfx950.kda_chunkwise import (
        KdaChunkPrepSpec,
        g_elem_dtype,
        kda_chunk_prep_signature,
    )

    base = KdaChunkPrepSpec()
    cases = {
        "kda cooked": base,
        "kda raw": dataclasses.replace(base, raw_inputs=True),
        "gdn raw": dataclasses.replace(
            base,
            gate_kind="gdn",
            raw_inputs=True,
            fuse_gate=True,
            fuse_qk_l2norm=True,
            fuse_beta_sigmoid=True,
        ),
    }
    seen = {}
    for name, spec in cases.items():
        declared = next(
            p["type"] for p in kda_chunk_prep_signature(spec) if p["name"] == "g_ptr"
        )
        want = g_elem_dtype(spec)
        assert (
            declared == f"ptr<{want}, global>"
        ), f"{name}: signature {declared} disagrees with g_elem_dtype -> {want}"
        seen[name] = want

    # the three cases must not collapse: raw KDA differs from the other two,
    # or the helper is not discriminating and the test cannot catch drift
    assert seen["kda raw"] != seen["gdn raw"], seen
    assert seen["kda cooked"] == "f32" and seen["gdn raw"] == "f32", seen


def test_non_power_of_two_kv_group_is_rejected():
    """kv_group=3 is arithmetically fine and refused anyway.

    `khead = head // kv_group` is emitted per staged element. A power-of-two
    divisor lowers to a shift; 3 lowers to a magic-number multiply-and-shift in
    the inner loop. That is a silent cost nobody would trace back to a head-count
    ratio, so the validator refuses it rather than paying it quietly. Real GQA
    ratios are 2/4/8.
    """
    import dataclasses

    from kernels.gfx950.kda_chunkwise import KdaChunkPrepSpec, is_valid_spec

    gdn = KdaChunkPrepSpec(
        gate_kind="gdn",
        raw_inputs=True,
        fuse_gate=True,
        fuse_qk_l2norm=True,
        fuse_beta_sigmoid=True,
    )
    for good in (1, 2, 4, 8):
        ok, why = is_valid_spec(dataclasses.replace(gdn, kv_group=good))
        assert ok, f"kv_group={good} should be accepted: {why}"
    for bad in (3, 5, 6, 12):
        ok, why = is_valid_spec(dataclasses.replace(gdn, kv_group=bad))
        assert not ok, f"kv_group={bad} should be refused"
        assert "power of two" in why, why


def test_shortcut_rejections_say_they_are_shortcuts():
    """A rejection's reason must distinguish 'impossible' from 'not wired yet'.

    Both of these are code-path facts, not hardware limits: the GQA gather is
    gate-independent, and fuse_qk_l2norm is emitted in a branch orthogonal to
    gate_kind. A reader who cannot tell the difference concludes the door is
    closed when it was simply never opened.
    """
    import dataclasses

    from kernels.gfx950.kda_chunkwise import KdaChunkPrepSpec, is_valid_spec

    kda_gqa = dataclasses.replace(KdaChunkPrepSpec(), kv_group=2)
    ok, why = is_valid_spec(kda_gqa)
    assert not ok and "NOT a hardware limit" in why, why

    gdn_unfused = KdaChunkPrepSpec(
        gate_kind="gdn",
        raw_inputs=True,
        fuse_gate=True,
        fuse_qk_l2norm=False,
        fuse_beta_sigmoid=True,
    )
    ok, why = is_valid_spec(gdn_unfused)
    assert not ok and "NOT a hardware limit" in why, why


class TestI32IndexSpanGuard:
    """Host-side guard against signed 32-bit element index overflow in the
    gfx950 chunkwise KDA / GDN kernels (CPU-only, before compile or launch)."""

    def test_exact_i32_max_passes_and_one_above_raises(self):
        from builders.common.kda_host import I32_MAX, check_i32_index_span

        # Exact 2**31 - 1 elements (Mersenne prime) passes cleanly.
        assert (
            check_i32_index_span(
                batch=1,
                tseq=I32_MAX,
                heads=1,
                head_k=1,
                head_v=0,
                chunk=0,
                kv_group=1,
            )
            == I32_MAX
        )
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(
                batch=1,
                tseq=I32_MAX + 1,
                heads=1,
                head_k=1,
                head_v=0,
                chunk=0,
                kv_group=1,
            )

    @pytest.mark.parametrize(
        "family, kwargs",
        [
            (
                "raw q/k",
                dict(batch=1, heads=1, tseq="N", head_k=1, head_v=0, chunk=0),
            ),
            (
                "raw v/o",
                dict(batch=1, heads=1, tseq=1, head_k=1, head_v="N", chunk=0),
            ),
            (
                "packed tiles (C*DK)",
                dict(num_tiles=1, head_k="N", head_v=0, chunk=1),
            ),
            # chunk=1, head_k=1 is the only exact-I32_MAX shape for C*C, so it
            # ties with C*DK; the boundary is still pinned.
            (
                "packed tiles (C*C)",
                dict(num_tiles="N", head_k=1, head_v=0, chunk=1),
            ),
            (
                "packed v/o (C*DV)",
                dict(num_tiles=1, head_k=1, head_v="N", chunk=1),
            ),
            (
                "state (DV*DK)",
                dict(bh=1, head_k=1, head_v="N", chunk=0),
            ),
        ],
    )
    def test_each_span_family_boundary(self, family, kwargs):
        from builders.common.kda_host import I32_MAX, check_i32_index_span

        def with_n(n):
            return {k: (n if v == "N" else v) for k, v in kwargs.items()}

        assert check_i32_index_span(**with_n(I32_MAX)) == I32_MAX
        with pytest.raises(ValueError, match="i32") as excinfo:
            check_i32_index_span(**with_n(I32_MAX + 1))
        if family != "packed tiles (C*C)":
            assert family in str(excinfo.value)

    def test_head_v_and_chunk_are_required(self):
        from builders.common.kda_host import check_i32_index_span

        with pytest.raises(TypeError, match="head_v"):
            check_i32_index_span(num_tiles=1, chunk=32, head_k=128)
        with pytest.raises(TypeError, match="chunk"):
            check_i32_index_span(num_tiles=1, head_k=128, head_v=0)

    def test_partly_supplied_families_raise(self):
        from builders.common.kda_host import check_i32_index_span

        base = dict(head_k=128, head_v=128, chunk=32)
        with pytest.raises(ValueError, match="heads"):
            check_i32_index_span(batch=2, tseq=64, **base)
        with pytest.raises(ValueError, match="batch"):
            check_i32_index_span(heads=2, tseq=64, **base)
        with pytest.raises(ValueError, match="tseq"):
            check_i32_index_span(tseq=64, **base)
        with pytest.raises(ValueError, match="nc"):
            check_i32_index_span(nc=2, **base)
        with pytest.raises(ValueError, match="num_tiles"):
            check_i32_index_span(num_tiles=2, head_k=128, head_v=0, chunk=0)
        with pytest.raises(ValueError, match="nc"):
            check_i32_index_span(bh=2, nc=2, head_k=128, head_v=0, chunk=0)
        with pytest.raises(ValueError, match="no packed form"):
            check_i32_index_span(bh=2, head_k=128, head_v=0, chunk=32)
        # State with an incomplete packed family must not pass silently.
        with pytest.raises(ValueError, match="no packed form"):
            check_i32_index_span(bh=2, head_k=128, head_v=128, chunk=32)
        with pytest.raises(ValueError, match="no packed form"):
            check_i32_index_span(batch=2, heads=4, head_k=128, head_v=128, chunk=32)
        # A state-only launch says so with chunk=0; the full forms still pass.
        assert (
            check_i32_index_span(bh=2, head_k=128, head_v=128, chunk=0) == 2 * 128 * 128
        )
        assert check_i32_index_span(num_tiles=2, head_k=128, head_v=0, chunk=32) > 0
        assert check_i32_index_span(bh=2, nc=2, head_k=128, head_v=128, chunk=32) > 0
        assert (
            check_i32_index_span(
                batch=2, heads=4, tseq=64, head_k=128, head_v=128, chunk=32
            )
            > 0
        )
        # tseq with a state-only call (chunk=0, no batch+heads) feeds no span.
        with pytest.raises(ValueError, match="tseq.*feeds no span"):
            check_i32_index_span(bh=2, tseq=10**9, head_k=128, head_v=128, chunk=0)
        # Valid raw and packed (bh + tseq, chunk > 0) tseq calls still pass.
        assert (
            check_i32_index_span(
                batch=2, heads=4, tseq=64, head_k=128, head_v=0, chunk=0
            )
            == 2 * 64 * 4 * 128
        )
        assert check_i32_index_span(bh=8, tseq=64, head_k=128, head_v=128, chunk=32) > 0
        with pytest.raises(ValueError, match="no span"):
            check_i32_index_span(head_k=128, head_v=0, chunk=0)
        with pytest.raises(ValueError, match="no span"):
            check_i32_index_span(bh=2, head_k=128, head_v=0, chunk=0)

    @pytest.mark.parametrize(
        "kwargs, text",
        [
            pytest.param(
                dict(kv_group=0, head_k=128, head_v=128, chunk=32, bh=2, nc=2),
                "kv_group must be positive, got 0",
                id="kv_group",
            ),
            pytest.param(
                dict(batch=2, tseq=64, head_k=128, head_v=128, chunk=32),
                "check_i32_index_span: batch and heads go together; heads is missing",
                id="batch-without-heads",
            ),
            pytest.param(
                dict(heads=2, tseq=64, head_k=128, head_v=128, chunk=32),
                "check_i32_index_span: batch and heads go together; batch is missing",
                id="heads-without-batch",
            ),
            pytest.param(
                dict(tseq=64, head_k=128, head_v=128, chunk=32),
                "check_i32_index_span: tseq given without batch+heads (raw "
                "token-major) or bh (packed tiles); the other half of the family "
                "is missing",
                id="tseq-without-batch-or-bh",
            ),
            pytest.param(
                dict(num_tiles=2, head_k=128, head_v=0, chunk=0),
                "check_i32_index_span: num_tiles=2 given but chunk=0; packed tiles "
                "need chunk > 0",
                id="num_tiles-without-chunk",
            ),
            pytest.param(
                dict(nc=2, head_k=128, head_v=128, chunk=32),
                "check_i32_index_span: nc given without bh (or batch+heads); "
                "packed tiles need the head count",
                id="nc-without-bh",
            ),
            pytest.param(
                dict(bh=2, nc=2, head_k=128, head_v=0, chunk=0),
                "check_i32_index_span: nc=2 given but chunk=0; packed tiles need "
                "chunk > 0",
                id="nc-without-chunk",
            ),
            pytest.param(
                dict(bh=2, head_k=128, head_v=0, chunk=32),
                "check_i32_index_span: chunk=32 given but no packed form is "
                "complete (need num_tiles, or bh/batch+heads with nc or tseq); "
                "pass chunk=0 for a launch with no packed tiles",
                id="chunk-without-a-packed-form",
            ),
            pytest.param(
                dict(bh=2, tseq=10**9, head_k=128, head_v=128, chunk=0),
                "check_i32_index_span: tseq=1000000000 given but it feeds no span; "
                "the raw token-major family needs batch and heads as well, and the "
                "packed form needs chunk > 0 (got chunk=0) with bh or batch+heads",
                id="tseq-feeds-no-span",
            ),
            pytest.param(
                dict(head_k=128, head_v=0, chunk=0),
                "check_i32_index_span: no span formed; supply raw (batch, heads, "
                "tseq), packed (num_tiles, or bh with nc/tseq, and chunk > 0) or "
                "state (bh with head_v > 0) arguments",
                id="no-span-formed",
            ),
        ],
    )
    def test_each_refusal_names_itself(self, kwargs, text):
        """One case per distinct refusal, matched on its whole text: a loose match
        let a neighbouring refusal stand in for a check that had been removed."""
        import re

        from builders.common.kda_host import check_i32_index_span

        with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
            check_i32_index_span(**kwargs)

    def test_raw_token_major_boundary_and_batch_wrap(self):
        from builders.common.kda_host import I32_MAX, check_i32_index_span

        # Largest valid chunk-aligned shape below 2**31:
        # 511 * 1024 * 32 * 128 = 2,143,289,344 <= 2**31 - 1.
        below = check_i32_index_span(
            batch=511,
            tseq=1024,
            heads=32,
            head_k=128,
            head_v=128,
            chunk=32,
            kv_group=1,
        )
        assert below == 511 * 1024 * 32 * 128 <= I32_MAX

        # Exact 2**31 boundary: 512 * 1024 * 32 * 128 = 2**31.
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(
                batch=512,
                tseq=1024,
                heads=32,
                head_k=128,
                head_v=128,
                chunk=32,
                kv_group=1,
            )

        # Concrete wrap case: batch index 1024 wraps 1024 * 4,194,304 = 2**32.
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(
                batch=1025,
                tseq=1024,
                heads=32,
                head_k=128,
                head_v=0,
                chunk=0,
                kv_group=1,
            )

        # GQA: raw q/k is 2**29, but raw v/o and workspace tiles reach 2**31.
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(
                batch=512,
                tseq=1024,
                heads=32,
                head_k=128,
                head_v=128,
                chunk=32,
                kv_group=4,
            )

    def test_flat_packed_and_state_boundaries(self):
        from builders.common.kda_host import I32_MAX, check_i32_index_span

        # Flat packed tiles [NT, C*DK]: 524287 * 32 * 128 < 2**31; 524288 == 2**31.
        # ``num_tiles`` alone is a complete packed launch (the non-raw run_prep).
        assert (
            check_i32_index_span(num_tiles=524287, chunk=32, head_k=128, head_v=0)
            == 524287 * 32 * 128
            <= I32_MAX
        )
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(num_tiles=524288, chunk=32, head_k=128, head_v=0)

        # State [BH, DV, DK] can overflow even when T < DK (nc=1, C=32).
        assert (
            check_i32_index_span(bh=131071, nc=1, chunk=32, head_k=128, head_v=128)
            == 131071 * 128 * 128
            <= I32_MAX
        )
        with pytest.raises(ValueError, match="i32"):
            check_i32_index_span(bh=131072, nc=1, chunk=32, head_k=128, head_v=128)

    def test_host_builders_reject_before_compile_or_launch(self):
        from types import SimpleNamespace

        from builders.gfx950.kda import (
            gdn_prefill,
            kda_chunk_fused,
            kda_chunk_prep,
            kda_chunk_split,
        )

        # Raw prep: batch=1025, tseq=1024, heads=32, head_k=128 wraps i32.
        raw_prep = KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_gate=True,
            fuse_qk_l2norm=True,
            fuse_beta_sigmoid=True,
        )
        with pytest.raises(ValueError, match="i32"):
            kda_chunk_prep.run_prep(
                raw_prep,
                None,
                None,
                None,
                None,
                None,
                1.0,
                batch=1025,
                heads=32,
                tseq=1024,
                nc=32,
            )

        # Packed prep: 524288 tiles * 32 * 128 == 2**31.
        fake_q = SimpleNamespace(shape=(524288, 32 * 128))
        with pytest.raises(ValueError, match="i32"):
            kda_chunk_prep.run_prep(
                KdaChunkPrepSpec(), fake_q, None, None, None, None, 1.0
            )

        # Fused: bh=512*32=16384, nc=32 -> 16384 * 32 * 32 * 128 == 2**31.
        with pytest.raises(ValueError, match="i32"):
            kda_chunk_fused.run_fused(
                KdaChunkFusedSpec(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1.0,
                bh=512 * 32,
                nc=32,
            )

        # Scan (token-major) and raw split: batch=1025, heads=32, tseq=1024.
        scan_tm = KdaChunkScanSpec(token_major_io=True)
        with pytest.raises(ValueError, match="i32"):
            kda_chunk_split.run_scan(
                scan_tm,
                None,
                None,
                None,
                None,
                bh=1025 * 32,
                nc=32,
                batch=1025,
                heads=32,
                tseq=1024,
            )
        with pytest.raises(ValueError, match="i32"):
            kda_chunk_split.run_raw_split(
                scan_tm,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1.0,
                batch=1025,
                heads=32,
                tseq=1024,
            )

        # GDN prefill validator with lightweight shape/dtype stubs (no allocation).
        import numpy as np

        scan_gdn, prep_gdn = gdn_prefill.gdn_specs(128, 128, kv_group=1, with_h0=False)
        io_dt = np.dtype(np.uint16)
        f32 = np.dtype(np.float32)
        stub = lambda shape, dt: SimpleNamespace(shape=shape, dtype=dt)  # noqa: E731
        B, T, H = 1025, 1024, 32
        with pytest.raises(ValueError, match="i32"):
            gdn_prefill._validate_prefill_inputs(
                scan_gdn,
                prep_gdn,
                stub((B, T, H, 128), io_dt),
                stub((B, T, H, 128), io_dt),
                stub((B, T, H, 128), io_dt),
                stub((B, T, H), f32),
                stub((B, T, H), f32),
                stub((H,), f32),
                stub((H,), f32),
                None,
            )

    def test_dispatchers_reject_overflow_and_admit_below_boundary(self):
        from dispatch.gdn import GdnPrefillRequest, dispatch_gdn_prefill
        from dispatch.kda import KdaRequest, dispatch_kda

        ok_kda = KdaRequest(
            batch=511,
            num_heads=32,
            seqlen=1024,
            arch="gfx950",
            head_k=128,
            head_v=128,
            chunk_size=32,
        )
        assert dispatch_kda(ok_kda).candidate.name == "kda_gfx950_chunk_fused"

        for bad_batch in (512, 1025):
            bad_kda = KdaRequest(
                batch=bad_batch,
                num_heads=32,
                seqlen=1024,
                arch="gfx950",
                head_k=128,
                head_v=128,
                chunk_size=32,
            )
            with pytest.raises(ValueError, match="i32"):
                dispatch_kda(bad_kda)

        ok_gdn = GdnPrefillRequest(
            batch=511,
            seqlen=1024,
            arch="gfx950",
            num_k_heads=32,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            algorithm="chunk_prep",
        )
        assert (
            dispatch_gdn_prefill(ok_gdn).candidate.name
            == "gdn_prefill_gfx950_chunk_prep"
        )

        for bad_batch in (512, 1025):
            bad_gdn = GdnPrefillRequest(
                batch=bad_batch,
                seqlen=1024,
                arch="gfx950",
                num_k_heads=32,
                num_v_heads=32,
                head_k_dim=128,
                head_v_dim=128,
                algorithm="chunk_prep",
            )
            with pytest.raises(ValueError, match="i32"):
                dispatch_gdn_prefill(bad_gdn)

    def test_candidate_support_reports_i32_boundary(self):
        """``support()`` answers ``(False, reason)`` just above the boundary and
        ``(True, ...)`` exactly below it, for KDA and GDN prefill on gfx950."""
        from dispatch.gdn import GdnPrefillRequest
        from dispatch.gdn import prefill_gfx950 as gdn_gfx950
        from dispatch.kda import KdaRequest
        from dispatch.kda import gfx950 as kda_gfx950

        def kda(batch):
            return KdaRequest(
                batch=batch,
                num_heads=32,
                seqlen=1024,
                arch="gfx950",
                head_k=128,
                head_v=128,
                chunk_size=32,
            )

        def gdn(batch):
            return GdnPrefillRequest(
                batch=batch,
                seqlen=1024,
                arch="gfx950",
                num_k_heads=32,
                num_v_heads=32,
                head_k_dim=128,
                head_v_dim=128,
                algorithm="chunk_prep",
            )

        kda_cand = kda_gfx950._fused_candidate()
        assert kda_cand.admits(kda(511))[0]
        for bad in (512, 1025):
            ok, why = kda_cand.admits(kda(bad))
            assert not ok and "i32" in why, why

        (cand,) = [
            c
            for c in gdn_gfx950.candidates()
            if c.name == "gdn_prefill_gfx950_chunk_prep"
        ]
        assert cand.admits(gdn(511))[0]
        for bad in (512, 1025):
            ok, why = cand.admits(gdn(bad))
            assert not ok and "i32" in why, why

    def test_dispatcher_i32_checks_agree_with_host_guard(self):
        """The dispatcher's span verdict (``i32_span_verdict``, one call of the
        host guard) and the host launch guard (``check_i32_index_span``, which a
        launch calls once per launch form) give the same ok/refused answer for
        every shape the dispatcher could admit: chunk in (16, 32) and a whole
        number of chunks. Fixed-seed random shapes plus, for each span family,
        shapes exactly at and one chunk past the 2**31 - 1 limit."""
        import random

        from builders.common.kda_host import I32_MAX, check_i32_index_span
        from dispatch.gdn import GdnPrefillRequest
        from dispatch.kda import KdaRequest
        from kernels.common.kda_i32_span import i32_span_verdict

        def host_ok(b, h, t, dk, dv, c, g):
            # The three launch shapes: raw token-major, raw plus packed, dense.
            for kw in (
                dict(batch=b, heads=h, tseq=t, chunk=c, kv_group=g),
                dict(
                    batch=b, heads=h, tseq=t, bh=b * h, nc=t // c, chunk=c, kv_group=g
                ),
                dict(bh=b * h, nc=t // c, chunk=c),
            ):
                try:
                    check_i32_index_span(head_k=dk, head_v=dv, **kw)
                except ValueError:
                    return False
            return True

        shapes = []
        rng = random.Random(20240601)
        for _ in range(4500):
            b = rng.choice([1, 2, 4, 8, 16])
            h = rng.choice([1, 2, 4, 8, 16, 32, 48, 64])
            c = rng.choice([16, 32])
            dk = rng.choice([64, 128, 192, 256])
            dv = rng.choice([64, 128, 192, 256])
            g = rng.choice([g for g in (1, 2, 4, 8) if h % g == 0])
            t_hi = (1 << 33) // (c * b * h * max(dk, dv, c)) + 2
            t = c * rng.randint(1, t_hi) + (1 if rng.random() < 0.1 else 0)
            shapes.append((b, h, t, dk, dv, c, g))
        # Boundary: the largest whole-chunk T at the limit, and one chunk past
        # it, with the widest of dk / dv / chunk being each in turn.
        for b, h, dk, dv, c in (
            (1, 1, 128, 128, 32),  # q/k and v/o width 128
            (2, 4, 64, 256, 16),  # v/o is widest
            (2, 4, 256, 64, 16),  # q/k is widest
            (1, 8, 8, 8, 32),  # chunk is widest (C*C tiles)
            (3, 7, 16, 16, 16),
        ):
            width = max(dk, dv, c)
            t_at = (I32_MAX // (b * h * width)) // c * c
            shapes += [(b, h, t_at, dk, dv, c, 1), (b, h, t_at + c, dk, dv, c, 1)]
        # State span (bh * dv * dk) at and past the limit with a tiny T.
        for heads in (32767, 32768):
            shapes.append((1, heads, 32, 256, 256, 32, 1))

        compared = skipped = refused = 0
        for b, h, t, dk, dv, c, g in shapes:
            kreq = KdaRequest(
                batch=b,
                seqlen=t,
                arch="gfx950",
                num_heads=h,
                head_k=dk,
                head_v=dv,
                chunk_size=c,
            )
            greq = GdnPrefillRequest(
                batch=b,
                seqlen=t,
                arch="gfx950",
                num_k_heads=h // g,
                num_v_heads=h,
                head_k_dim=dk,
                head_v_dim=dv,
                chunk_size=c,
            )
            if kreq.num_chunks == 0 or greq.num_chunks == 0:
                skipped += 1
                continue
            expect = host_ok(b, h, t, dk, dv, c, g)
            kok = i32_span_verdict(
                batch=b, heads=h, tseq=t, head_k=dk, head_v=dv, chunk=c
            )[0]
            gok = i32_span_verdict(
                batch=b, heads=h, tseq=t, head_k=dk, head_v=dv, chunk=c, kv_group=g
            )[0]
            assert kok == expect, ("kda", b, h, t, dk, dv, c, g, kok, expect)
            assert gok == expect, ("gdn", b, h, t, dk, dv, c, g, gok, expect)
            compared += 1
            refused += not expect
        assert compared + skipped == len(shapes)
        assert skipped >= 100, skipped  # ragged T is the dispatcher's other check
        assert compared >= 3000, (compared, skipped)
        # Both verdicts must occur, or the test compares nothing of substance.
        assert 500 <= refused < compared - 500, (compared, refused)

    def test_dispatchers_pass_the_launch_shape_to_the_shared_span_check(
        self, monkeypatch
    ):
        """Both dispatchers call ``i32_span_verdict`` with the request's shape; the
        GDN one with the request's kv group, as the launch does."""
        from dispatch.gdn import GdnPrefillRequest
        from dispatch.gdn import prefill_gfx950 as gdn_gfx950
        from dispatch.kda import KdaRequest
        from dispatch.kda import gfx950 as kda_gfx950

        seen = {}

        def spy(name):
            def verdict(**kwargs):
                seen[name] = kwargs
                return True, "ok"

            return verdict

        monkeypatch.setattr(kda_gfx950, "i32_span_verdict", spy("kda"))
        monkeypatch.setattr(gdn_gfx950, "i32_span_verdict", spy("gdn"))
        kreq = KdaRequest(
            batch=3,
            num_heads=32,
            seqlen=1024,
            arch="gfx950",
            head_k=128,
            head_v=128,
            chunk_size=32,
        )
        greq = GdnPrefillRequest(
            batch=3,
            seqlen=1024,
            arch="gfx950",
            num_k_heads=8,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            algorithm="chunk_prep",
        )
        assert kda_gfx950._fused_candidate().admits(kreq)[0]
        (cand,) = [
            c
            for c in gdn_gfx950.candidates()
            if c.name == "gdn_prefill_gfx950_chunk_prep"
        ]
        assert cand.admits(greq)[0]
        assert seen["kda"] == dict(
            batch=3, heads=32, tseq=1024, head_k=128, head_v=128, chunk=32
        )
        assert seen["gdn"] == dict(
            batch=3,
            heads=32,
            tseq=1024,
            head_k=128,
            head_v=128,
            chunk=32,
            kv_group=4,
        )

    def test_dispatchers_define_no_i32_constant_of_their_own(self):
        """The span limit and formula live in ``kernels.common.kda_i32_span``; a
        dispatcher copy of either is how they drifted before."""
        from dispatch.gdn import prefill_gfx950 as gdn_gfx950
        from dispatch.kda import gfx950 as kda_gfx950

        for module in (kda_gfx950, gdn_gfx950):
            assert not hasattr(module, "_I32_MAX"), module.__name__
            assert not hasattr(module, "_check_i32_span"), module.__name__


@pytest.mark.parametrize("kv_group", [0, -1])
def test_check_i32_index_span_refuses_non_positive_kv_group(kv_group):
    """``kv_group`` divides the head count; zero or negative is refused by name
    before any span forms, on both the raw and the packed path."""
    from builders.common.kda_host import check_i32_index_span

    with pytest.raises(ValueError, match="kv_group must be positive"):
        check_i32_index_span(
            batch=1,
            heads=4,
            tseq=64,
            head_k=128,
            head_v=128,
            chunk=32,
            kv_group=kv_group,
        )
    with pytest.raises(ValueError, match="kv_group must be positive"):
        check_i32_index_span(
            num_tiles=2, head_k=128, head_v=0, chunk=32, kv_group=kv_group
        )


@pytest.mark.parametrize("field_name", ["head_k", "head_v"])
@pytest.mark.parametrize("bad", [True, False, 128.0])
@pytest.mark.parametrize("cls", [KdaChunkPrepSpec, KdaChunkFusedSpec, KdaChunkScanSpec])
def test_spec_int_fields_refuse_bool_and_float(cls, bad, field_name):
    """The strict-int check (``type(val) is not int``) refuses a bool or a float
    for ``head_k``/``head_v`` with a TypeError naming the field, the C++
    bridge's text, without needing the C++ engine."""
    with pytest.raises(TypeError, match=f"^{field_name} must be an int$"):
        cls(**{field_name: bad})


@pytest.mark.parametrize("block_size", [0, 32])
def test_scan_refuses_zero_head_v_with_zero_waves(block_size):
    """The v-slice equality holds for head_v == 0 with zero waves: the validator
    used to divide by the block size (block_size 0) or admit it (block_size 32).
    It now refuses cleanly, with the text the C++ validator uses."""
    head_v = 0
    spec = KdaChunkScanSpec(head_v=head_v, tile=KdaTileSpec(block_size=block_size))
    ok, why = is_valid_scan_spec(spec, arch="gfx950")
    assert not ok
    assert why == (
        f"head_v ({head_v}) must be positive; block_size ({block_size}) "
        "must hold at least one wave of 64 threads"
    )
    with pytest.raises(ValueError, match="must be positive; block_size"):
        build_kda_chunk_scan(spec, arch="gfx950")


def test_scan_zero_block_size_with_a_value_extent_keeps_its_equality_text():
    ok, why = is_valid_scan_spec(
        KdaChunkScanSpec(tile=KdaTileSpec(block_size=0)), arch="gfx950"
    )
    assert not ok
    assert why.startswith("v slice (128) must equal waves (0) * scan atom m")


def test_single_wave_prep_is_refused_and_fused_still_admits_it():
    """The prep kernel overlaps Kt with the wave-0 solve on ``BLOCK - 64``
    helper threads, so a 64-thread block is refused before the builder divides
    by zero; the fused kernel only overlaps at block_size >= 512 and keeps it."""
    tile = KdaTileSpec(chunk=32, tile_atom_m=32, block_size=64, solve_block=16)
    prep = KdaChunkPrepSpec(head_k=32, tile=tile)
    want = (
        "block_size (64) must exceed 64 so the prep kernel has threads outside "
        "wave 0 to overlap Kt with the solve"
    )
    assert is_valid_spec(prep, arch=ARCH) == (False, want)
    with pytest.raises(ValueError, match=re.escape(want)):
        build_kda_chunk_prep(prep, arch=ARCH)

    fused = KdaChunkFusedSpec(
        head_k=16,
        head_v=16,
        tile=KdaTileSpec(
            chunk=32, block_size=64, tile_atom_m=32, solve_block=8, scan_atom_m=16
        ),
    )
    assert is_valid_fused_spec(fused, arch=ARCH) == (True, "ok")
    build_kda_chunk_fused(fused, arch=ARCH)


@pytest.mark.parametrize("solve_block", [0, -8])
def test_non_positive_solve_block_is_refused(solve_block):
    """``chunk % solve_block`` must not divide by zero (or admit a negative
    block) in the prep or the fused validator."""
    want = f"solve_block ({solve_block}) must be positive"
    prep = KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=solve_block))
    assert is_valid_spec(prep, arch=ARCH) == (False, want)
    fused_tile = dataclasses.replace(KdaChunkFusedSpec().tile, solve_block=solve_block)
    fused = KdaChunkFusedSpec(tile=fused_tile)
    assert is_valid_fused_spec(fused, arch=ARCH) == (False, want)


@pytest.mark.parametrize("bound", [0.0, 1.5, math.inf, -math.inf, math.nan])
def test_fused_kda_gate_needs_a_finite_negative_lower_bound(bound):
    """``lower_bound * sigmoid(...)`` is the log decay: a non-negative bound turns
    decay into growth, a non-finite one poisons every token."""
    spec = KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=bound)
    assert is_valid_spec(spec, arch=ARCH) == (
        False,
        f"lower_bound must be finite negative for the fused KDA gate, got {bound}",
    )


def test_lower_bound_is_unread_without_the_fused_kda_gate():
    """Only the fused KDA gate reads ``lower_bound``; an unfused spec keeps it."""
    spec = KdaChunkPrepSpec(raw_inputs=True, fuse_qk_l2norm=True, lower_bound=1.5)
    assert is_valid_spec(spec, arch=ARCH) == (True, "ok")
    assert is_valid_spec(
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=-2), arch=ARCH
    ) == (True, "ok")


@pytest.mark.parametrize("bad", [True, False, "-5.0", None])
def test_lower_bound_refuses_non_numbers(bad):
    """An int or a float, not a bool: the engine's spec reader's text."""
    with pytest.raises(TypeError, match="^lower_bound must be a float$"):
        KdaChunkPrepSpec(lower_bound=bad)


@pytest.mark.parametrize(
    ("cls", "to_dict"),
    [
        (KdaChunkPrepSpec, kda_chunk_prep_spec_to_dict),
        (KdaChunkFusedSpec, kda_chunk_fused_spec_to_dict),
        (KdaChunkScanSpec, kda_chunk_scan_spec_to_dict),
    ],
)
def test_spec_to_dict_has_one_key_per_dataclass_field(cls, to_dict):
    """A field added to a spec must reach the engine, which refuses unknown keys."""
    d = to_dict(cls())
    assert d.keys() == {f.name for f in dataclasses.fields(cls)}
    assert d["tile"].keys() == {f.name for f in dataclasses.fields(KdaTileSpec)}
