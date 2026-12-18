# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU lane for the gfx942 chunkwise KDA split/fused kernel family."""

from __future__ import annotations

import dataclasses
import typing

import pytest
from rocke.tests.comgr import compile_kernel_or_skip

from kernels.gfx942 import kda_chunkwise
from kernels.common._family_lowering import lower_spec_family
from kernels.gfx942.kda_chunkwise import (
    LDS_LIMIT,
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
    kda_chunk_fused_grid,
    kda_chunk_fused_signature,
    kda_chunk_prep_grid,
    kda_chunk_prep_signature,
    kda_chunk_scan_grid,
    kda_chunk_scan_signature,
)

ARCH = "gfx942"


def _tile(**kwargs) -> KdaTileSpec:
    return KdaTileSpec(**kwargs)


class TestGfx942Defaults:
    def test_native_geometry(self):
        tile = KdaTileSpec()
        assert tile.chunk == 16
        assert tile.block_size == 256
        assert tile.tile_atom_m == 16
        assert tile.scan_atom_m == 16

    @pytest.mark.parametrize(
        ("spec", "validator"),
        [
            (KdaChunkPrepSpec(), is_valid_spec),
            (KdaChunkFusedSpec(), is_valid_fused_spec),
            (KdaChunkScanSpec(), is_valid_scan_spec),
        ],
    )
    def test_default_specs_are_admitted(self, spec, validator):
        ok, why = validator(spec, arch=ARCH)
        assert ok, why
        assert spec.lds_bytes() <= LDS_LIMIT

    def test_one_partition_is_64_value_channels(self):
        assert KdaChunkFusedSpec().head_v == 64
        assert KdaChunkScanSpec().head_v == 64
        assert KdaChunkFusedSpec().tile.num_waves == 4

    def test_gfx950_is_rejected(self):
        assert not is_valid_spec(KdaChunkPrepSpec(), arch="gfx950")[0]
        assert not is_valid_fused_spec(KdaChunkFusedSpec(), arch="gfx950")[0]
        assert not is_valid_scan_spec(KdaChunkScanSpec(), arch="gfx950")[0]


class TestPrepSpec:
    @pytest.mark.parametrize(
        ("kwargs", "needle"),
        [
            ({"chunk": 64}, "atom"),
            ({"block_size": 128}, "block_size"),
            ({"pad_cb": 4}, "8"),
            ({"solve_block": 4}, "8"),
            ({"solve_block": 12}, "divide"),
            ({"tile_atom_m": 24}, "tile_atom_m"),
        ],
    )
    def test_structural_rejections(self, kwargs, needle):
        ok, why = is_valid_spec(KdaChunkPrepSpec(tile=_tile(**kwargs)), arch=ARCH)
        assert not ok
        assert needle in why

    def test_c32_exceeds_gfx942_lds(self):
        spec = KdaChunkPrepSpec(tile=_tile(chunk=32, tile_atom_m=16, scan_atom_m=16))
        ok, why = is_valid_spec(spec, arch=ARCH)
        assert not ok
        assert "LDS" in why

    def test_invalid_dtype(self):
        assert not is_valid_spec(KdaChunkPrepSpec(dtype="fp16"), arch=ARCH)[0]


class TestFusedSpec:
    def test_full_dv128_workgroup_is_rejected(self):
        """gfx942 uses two DV64 workgroups rather than one DV128 group."""
        ok, why = is_valid_fused_spec(KdaChunkFusedSpec(head_v=128), arch=ARCH)
        assert not ok
        assert "head_v" in why

    def test_overlay_and_prefetch_cannot_alias(self):
        bad = KdaChunkFusedSpec(overlay_lds=True)
        ok, why = is_valid_fused_spec(bad, arch=ARCH)
        assert not ok
        assert "prefetch_inputs=False" in why


class TestScanSpec:
    def test_scan_uses_one_lds_residency(self):
        spec = KdaChunkScanSpec()
        assert spec.min_occupancy == 1
        assert spec.lds_bytes() <= LDS_LIMIT
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(min_occupancy=2), arch=ARCH)
        assert not ok
        assert "workgroups per CU" in why

    def test_wave_partition_must_cover_value_slice(self):
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(head_v=128), arch=ARCH)
        assert not ok
        assert "head_v" in why

    @pytest.mark.parametrize("kwargs", [{"pad_dk": 4}, {"pad_cb": 4}])
    def test_staging_alignment(self, kwargs):
        ok, why = is_valid_scan_spec(KdaChunkScanSpec(tile=_tile(**kwargs)), arch=ARCH)
        assert not ok
        assert "8" in why

    @pytest.mark.parametrize("min_occupancy", [0, -1])
    def test_non_positive_min_occupancy_rejected(self, min_occupancy):
        ok, why = is_valid_scan_spec(
            KdaChunkScanSpec(min_occupancy=min_occupancy), arch=ARCH
        )
        assert not ok
        assert "must be positive" in why


@pytest.mark.parametrize(
    "builder,spec",
    [
        (build_kda_chunk_prep, KdaChunkPrepSpec()),
        (build_kda_chunk_fused, KdaChunkFusedSpec()),
        (build_kda_chunk_scan, KdaChunkScanSpec()),
    ],
)
def test_builds_and_compiles(builder, spec):
    artifact = compile_kernel_or_skip(builder(spec), arch=ARCH)
    assert artifact.hsaco_bytes > 0


def test_names_are_distinct_and_encode_gfx942_geometry():
    names = {
        KdaChunkPrepSpec().kernel_name(),
        KdaChunkFusedSpec().kernel_name(),
        KdaChunkScanSpec().kernel_name(),
    }
    assert len(names) == 3
    for name in names:
        assert "dk128" in name
        assert "dv64" in name
        assert "c16" in name


def test_scan_state_flags_are_encoded_in_kernel_name():
    names = {
        (h0, ht): KdaChunkScanSpec(
            has_initial_state=h0, store_final_state=ht
        ).kernel_name()
        for h0 in (False, True)
        for ht in (False, True)
    }

    assert len(set(names.values())) == 4
    assert names[False, True].endswith("_sa16")
    assert names[True, True].endswith("_sa16_h0")
    assert names[False, False].endswith("_sa16_noht")
    assert names[True, False].endswith("_sa16_h0_noht")


def _sig_names(signature) -> list[str]:
    return [arg["name"] for arg in signature]


@pytest.mark.parametrize(
    "builder, spec, signature_fn, expected",
    [
        (
            build_kda_chunk_prep,
            KdaChunkPrepSpec(),
            kda_chunk_prep_signature,
            [
                "q_ptr",
                "k_ptr",
                "g_ptr",
                "beta_ptr",
                "a_ptr",
                "gk_ptr",
                "gq_ptr",
                "aqk_ptr",
                "kt_ptr",
                "dec_ptr",
                "scale",
            ],
        ),
        (
            build_kda_chunk_scan,
            KdaChunkScanSpec(),
            kda_chunk_scan_signature,
            [
                "a_ptr",
                "gk_ptr",
                "gq_ptr",
                "aqk_ptr",
                "kt_ptr",
                "dec_ptr",
                "v_ptr",
                "o_ptr",
                "h0_ptr",
                "ht_ptr",
                "nc",
            ],
        ),
        (
            build_kda_chunk_fused,
            KdaChunkFusedSpec(),
            kda_chunk_fused_signature,
            [
                "q_ptr",
                "k_ptr",
                "g_ptr",
                "beta_ptr",
                "v_ptr",
                "o_ptr",
                "h0_ptr",
                "ht_ptr",
                "scale",
                "nc",
            ],
        ),
    ],
)
def test_kernel_params_match_published_signature(builder, spec, signature_fn, expected):
    """CPU lane: ABI names, not GPU values.

    Catches a builder that adds a kernarg without updating the launcher
    signature. Numeric coverage for B>1 / multi-head stays in
    ``test_kda_chunkwise_gfx942_numeric.py``.
    """
    kernel = builder(spec)
    names = _sig_names(signature_fn(spec))
    assert names == expected
    assert [param.name for param in kernel.params] == names


def test_grids_scale_with_batch_heads_and_chunks():
    """Prep is one workgroup per chunk; scan/fused are one per (batch, head)."""
    b, h, nc = 2, 4, 16
    bh, num_tiles = b * h, b * h * nc
    assert kda_chunk_prep_grid(KdaChunkPrepSpec(), num_tiles) == (num_tiles, 1, 1)
    assert kda_chunk_scan_grid(KdaChunkScanSpec(), bh) == (bh, 1, 1)
    assert kda_chunk_fused_grid(KdaChunkFusedSpec(), bh) == (bh, 1, 1)


@pytest.mark.parametrize(
    "fn",
    [
        lower_spec_family,
        kda_chunkwise.lower_kda_chunk_prep,
        kda_chunkwise.lower_kda_chunk_fused,
        kda_chunkwise.lower_kda_chunk_scan,
    ],
)
def test_lowering_annotations_resolve(fn):
    """``from __future__ import annotations`` defers names, so a missing import
    (``Optional``) only shows when something resolves the hints."""
    hints = typing.get_type_hints(fn)
    assert hints["backend"] == typing.Optional[str]


@pytest.mark.parametrize(
    "head_v, block_size",
    [(0, 0), (0, 32), (-16, -64)],
)
def test_scan_refuses_non_positive_head_v_with_non_positive_waves(head_v, block_size):
    """``head_v == atom.m * waves`` holds for head_v == 0 with zero waves (and for
    a negative pair), so the equality alone admitted them and the builders then
    divided by the block size. The validator refuses them cleanly instead."""
    spec = KdaChunkScanSpec(head_v=head_v, tile=KdaTileSpec(block_size=block_size))
    ok, why = is_valid_scan_spec(spec, arch="gfx942")
    assert not ok
    assert why == (
        f"head_v ({head_v}) must be positive; block_size ({block_size}) "
        "must hold at least one wave of 64 threads"
    )
    with pytest.raises(ValueError, match="must be positive; block_size"):
        build_kda_chunk_scan(spec, arch="gfx942")


def test_scan_zero_block_size_with_a_value_extent_keeps_its_equality_text():
    ok, why = is_valid_scan_spec(
        KdaChunkScanSpec(tile=KdaTileSpec(block_size=0)), arch="gfx942"
    )
    assert not ok
    assert why.startswith("head_v (64) must equal scan atom.m * waves (16 * 0 = 0)")


@pytest.mark.parametrize("bad", [True, False, 1.0])
@pytest.mark.parametrize(
    "make, field",
    [
        (lambda v: KdaChunkPrepSpec(head_k=v), "head_k"),
        (lambda v: KdaChunkFusedSpec(head_v=v), "head_v"),
        (lambda v: KdaChunkScanSpec(min_occupancy=v), "min_occupancy"),
        (lambda v: KdaTileSpec(chunk=v), "chunk"),
    ],
)
def test_int_fields_refuse_bool_and_float(make, field, bad):
    """The strict-int guard (``rocke.helpers.spec.require_int_fields``) is the
    Python half of the C++ bridge's exact-int rule: a bool or a float for an int
    field is a TypeError naming the field, without the C++ engine."""
    with pytest.raises(TypeError, match=f"^{field} must be an int$"):
        make(bad)


@pytest.mark.parametrize("solve_block", [0, -8])
def test_non_positive_solve_block_is_refused(solve_block):
    """``chunk % solve_block`` must not divide by zero (or admit a negative
    block) in the prep or the fused validator."""
    want = f"solve_block ({solve_block}) must be positive"
    tile = KdaTileSpec(solve_block=solve_block)
    assert is_valid_spec(KdaChunkPrepSpec(tile=tile), arch=ARCH) == (False, want)
    assert is_valid_fused_spec(KdaChunkFusedSpec(tile=tile), arch=ARCH) == (False, want)


@pytest.mark.parametrize(
    ("cls", "to_dict"),
    [
        (KdaChunkPrepSpec, kda_chunkwise.kda_chunk_prep_spec_to_dict),
        (KdaChunkFusedSpec, kda_chunkwise.kda_chunk_fused_spec_to_dict),
        (KdaChunkScanSpec, kda_chunkwise.kda_chunk_scan_spec_to_dict),
    ],
)
def test_spec_to_dict_has_one_key_per_dataclass_field(cls, to_dict):
    """A field added to a spec must reach the engine, which refuses unknown keys."""
    d = to_dict(cls())
    assert d.keys() == {f.name for f in dataclasses.fields(cls)}
    assert d["tile"].keys() == {f.name for f in dataclasses.fields(KdaTileSpec)}
