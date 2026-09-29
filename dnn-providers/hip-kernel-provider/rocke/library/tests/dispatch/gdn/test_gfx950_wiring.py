# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU contract tests for the gfx950 GDN decode candidate registry."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from dispatch.gdn import (
    GdnDecodeRequest,
    dispatch_gdn_decode,
    dispatch_gdn_decode_all,
    gdn_candidates,
)
from dispatch.gdn.gfx950 import ARCH, CONFIGURED_TILES, DEFAULT_TILE, make_spec
from kernels.gfx950.gdn_decode import is_valid_spec
from rocke.dispatch.core import stable_json_hash


def _req(batch: int = 16, **changes) -> GdnDecodeRequest:
    return GdnDecodeRequest(batch=batch, arch=ARCH, **changes)


def _tile(spec) -> tuple[int, int, int]:
    return spec.num_warps, spec.warp_threads_k, spec.blocks_per_v_dim


def _legal_results(req: GdnDecodeRequest | None = None):
    return dispatch_gdn_decode_all(req or _req())


def test_c03_registry_benchmark_bijection():
    assert len(_legal_results()) == 54


def test_c04_stable_identity():
    assert len({candidate.spec_id for candidate in gdn_candidates()}) == 180


def test_c05_legal_compile_identity():
    assert len({result.kernel_id.compile_key for result in _legal_results()}) == 54


def test_c06_validator_authority():
    req = _req()
    admitted = {_tile(result.spec) for result in _legal_results(req)}
    expected = {
        tile for tile in CONFIGURED_TILES if is_valid_spec(make_spec(req, tile), arch=ARCH)[0]
    }
    assert admitted == expected


def test_c07_shape_dependent_legality():
    with pytest.raises(ValueError, match="head_k_dim"):
        dispatch_gdn_decode(
            _req(head_k_dim=64, algorithm="warp_tiled", spec_id="nw4_wtk16_bpv8")
        )


def test_c08_explicit_representatives():
    test_explicit_representatives_select_exact_tile_at_every_batch()


def test_c09_every_legal_pin():
    req = _req()
    for result in _legal_results(req):
        assert dispatch_gdn_decode(
            replace(req, algorithm="warp_tiled", spec_id=result.candidate.spec_id)
        ).candidate.spec_id == result.candidate.spec_id


def test_c10_explicit_rejection():
    with pytest.raises(ValueError, match="algorithm"):
        dispatch_gdn_decode(_req(algorithm="unknown"))


def test_c11_deterministic_auto_subprocess():
    import json
    import os
    import subprocess
    import sys

    code = (
        "import json; from dispatch.gdn import GdnDecodeRequest,dispatch_gdn_decode;"
        "print(json.dumps([dispatch_gdn_decode(GdnDecodeRequest(batch=b,arch='gfx950')).candidate.spec_id "
        "for _ in range(100) for b in (1,16,64,256)]))"
    )
    env = dict(os.environ)
    outputs = [
        subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]
    assert set(json.loads(outputs[0])) == {"nw2_wtk16_bpv8"}


def test_c12_auto_never_times(monkeypatch):
    import time

    monkeypatch.setattr(time, "perf_counter", lambda: (_ for _ in ()).throw(AssertionError))
    for batch in (1, 16, 64, 256):
        assert dispatch_gdn_decode(_req(batch)).candidate.spec_id == "nw2_wtk16_bpv8"


def test_c13_no_batch_winner_policy():
    from dispatch.gdn import gfx950

    for name in ("_TUNED_TILES", "TUNED_SPEC_IDS", "tile_for_batch", "spec_id_for_batch"):
        assert not hasattr(gfx950, name)


def test_c14_abi_and_launch_geometry():
    from dispatch.gdn.common import GDN_ABI_VERSION
    from kernels.gfx950.gdn_decode import gdn_decode_grid, gdn_decode_signature

    assert GDN_ABI_VERSION == "rocke-gdn-decode/v1"
    for batch in (1, 16, 64, 256):
        result = dispatch_gdn_decode(_req(batch))
        assert result.grid == gdn_decode_grid(batch, result.spec)
        assert result.block == (result.spec.num_warps * 64, 1, 1)
        assert tuple(result.signature) == tuple(gdn_decode_signature(result.spec))

def test_configured_count_and_identity_are_stable_and_unique():
    candidates = gdn_candidates()
    expected_ids = tuple(f"nw{nw}_wtk{wtk}_bpv{bpv}" for nw, wtk, bpv in CONFIGURED_TILES)
    assert len(CONFIGURED_TILES) == 180
    assert len(candidates) == 180
    assert tuple(candidate.spec_id for candidate in candidates) == expected_ids
    assert len({candidate.name for candidate in candidates}) == 180
    assert all(
        candidate.name == f"gdn_decode_gfx950_{candidate.spec_id}"
        for candidate in candidates
    )


def test_legal_d128_count_is_54_and_validator_is_authority():
    req = _req()
    results = _legal_results(req)
    expected = {
        tile
        for tile in CONFIGURED_TILES
        if is_valid_spec(make_spec(req, tile), arch=ARCH)[0]
    }
    assert len(expected) == 54
    assert {_tile(result.spec) for result in results} == expected
    assert len(results) == 54
    assert all(is_valid_spec(result.spec, arch=ARCH)[0] for result in results)


def test_legal_compile_identities_are_unique():
    results = _legal_results()
    identity_sets = (
        {result.candidate.name for result in results},
        {result.candidate.spec_id for result in results},
        {stable_json_hash(asdict(result.spec), n=16) for result in results},
        {result.spec.kernel_name() for result in results},
        {result.kernel_id.compile_key for result in results},
    )
    assert all(len(identities) == 54 for identities in identity_sets)


def test_explicit_representatives_select_exact_tile_at_every_batch():
    legal = _legal_results()
    selected = (legal[0], legal[len(legal) // 2], legal[-1])
    for batch in (1, 16, 64, 256):
        for expected in selected:
            result = dispatch_gdn_decode(
                _req(
                    batch,
                    algorithm=expected.candidate.algorithm,
                    spec_id=expected.candidate.spec_id,
                )
            )
            assert result.candidate.spec_id == expected.candidate.spec_id
            assert _tile(result.spec) == _tile(expected.spec)


def test_every_legal_pin_round_trips_and_illegal_pin_fails_loudly():
    req = _req()
    for expected in _legal_results(req):
        result = dispatch_gdn_decode(
            replace(
                req,
                algorithm=expected.candidate.algorithm,
                spec_id=expected.candidate.spec_id,
            )
        )
        assert result.candidate.spec_id == expected.candidate.spec_id
        assert _tile(result.spec) == _tile(expected.spec)

    with pytest.raises(ValueError, match="nw4_wtk16_bpv8"):
        dispatch_gdn_decode(
            _req(
                head_k_dim=64,
                algorithm="warp_tiled",
                spec_id="nw4_wtk16_bpv8",
            )
        )
    with pytest.raises(ValueError, match="does_not_exist"):
        dispatch_gdn_decode(
            _req(algorithm="warp_tiled", spec_id="does_not_exist")
        )


def test_auto_is_static_default_independent_of_batch():
    outcomes = []
    for batch in (1, 16, 64, 256):
        repeated = [dispatch_gdn_decode(_req(batch)) for _ in range(20)]
        assert {_tile(result.spec) for result in repeated} == {DEFAULT_TILE}
        assert len({result.candidate.spec_id for result in repeated}) == 1
        outcomes.append(repeated[0].candidate.spec_id)
    assert len(set(outcomes)) == 1


def test_d64_auto_falls_back_to_a_validator_approved_candidate():
    result = dispatch_gdn_decode(_req(head_k_dim=64))
    assert is_valid_spec(result.spec, arch=ARCH)[0]


def test_registry_and_benchmark_enumeration_have_identity_bijection():
    import importlib.util
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/gfx950/gdn/benchmark_gdn_decode.py"
    )
    spec = importlib.util.spec_from_file_location("gdn_registry_benchmark", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registered_results = module.registered_results

    req = _req()
    registry = _legal_results(req)
    benchmark = registered_results(req)

    def identities(results):
        return {
            (
                result.candidate.name,
                result.candidate.spec_id,
                result.kernel_id.spec_hash,
                result.spec.kernel_name(),
                result.kernel_id.compile_key,
            )
            for result in results
        }

    assert len(registry) == len(benchmark) == 54
    assert identities(registry) == identities(benchmark)
