# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dropout dump kernel on the host: arch refusal, name, ABI, both engines'
IR, and the launch checks of the dump array."""

from __future__ import annotations

import unittest

import pytest

from kernels.common import attention_dropout_dump as dump
from kernels.common._attention_dropout import DROPOUT_PARAMS
from rocke.tests.engines import lower_with_both_engines
from rocke.tests.host_arrays import HostArray

from ._dropout_mask_ir import assert_i64_byte_offsets

ARCHES = ("gfx942", "gfx950")
_SHAPE = (2, 3, 70, 203)
_DROPOUT = {"dropout_seed": 7, "dropout_offset": 11, "dropout_p": 0.25}


def test_unknown_arch_is_refused():
    with pytest.raises(ValueError, match="arch must be one of gfx942, gfx950"):
        dump.build_attention_dropout_dump(
            dump.AttentionDropoutDumpSpec(), arch="gfx1100"
        )


def test_support_predicate_takes_exactly_the_builders_arches():
    spec = dump.AttentionDropoutDumpSpec()
    for arch in ("gfx942", "gfx950"):
        assert dump.supports_attention_dropout_dump(spec, arch=arch) == (True, "")
    ok, reason = dump.supports_attention_dropout_dump(spec, arch="gfx1100")
    assert not ok and "gfx1100" in reason


def test_launch_on_unknown_arch_is_refused():
    with pytest.raises(ValueError, match="arch must be one of gfx942, gfx950"):
        dump.run_dropout_dump(HostArray(_SHAPE, "fp32"), arch="gfx1100", **_DROPOUT)


@pytest.mark.parametrize("arch", ARCHES)
def test_name_and_abi(arch):
    spec = dump.AttentionDropoutDumpSpec()
    names = [p["name"] for p in dump.attention_dropout_dump_signature(spec)]
    assert names == ["rng_dump", *(n for n, _ in DROPOUT_PARAMS), "seqlen_kv"]
    kernel = dump.build_attention_dropout_dump(spec, arch=arch)
    assert kernel.name == spec.kernel_name() == "rocke_attention_dropout_dump"
    assert [p.name.lstrip("%") for p in kernel.params] == names


def test_grid_is_one_workgroup_per_row():
    spec = dump.AttentionDropoutDumpSpec(block_threads=128)
    assert dump.attention_dropout_dump_grid(spec, _SHAPE) == (
        (2 * 3 * 70, 1, 1),
        (128, 1, 1),
    )


@pytest.mark.parametrize("block_threads", [0, 32, 96, 2048, 256.0, True])
def test_block_threads_off_the_power_of_two_range_is_refused(block_threads):
    with pytest.raises(ValueError, match="block_threads must be a power of two"):
        dump.AttentionDropoutDumpSpec(block_threads=block_threads)


@pytest.mark.parametrize("block_threads", [64, 128, 1024])
def test_block_threads_sets_the_workgroup_size(block_threads):
    kernel = dump.build_attention_dropout_dump(
        dump.AttentionDropoutDumpSpec(block_threads=block_threads), arch="gfx950"
    )
    assert kernel.attrs["max_workgroup_size"] == block_threads


@pytest.mark.parametrize("arch", ARCHES)
def test_cpp_engine_lowers_the_same_ir(arch):
    kernel = dump.build_attention_dropout_dump(
        dump.AttentionDropoutDumpSpec(), arch=arch
    )
    lower_with_both_engines(kernel, arch)


def _run(rng_dump, **kw):
    return dump.run_dropout_dump(rng_dump, arch="gfx942", **_DROPOUT, **kw)


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (HostArray(_SHAPE, "fp16"), "rng_dump must have dtype float32, got fp16"),
        (
            HostArray(_SHAPE[1:], "fp32"),
            r"rng_dump must be a non-empty \[B, Hq, Sq, Skv\]",
        ),
        (
            HostArray((2, 3, 0, 203), "fp32"),
            r"rng_dump must be a non-empty \[B, Hq, Sq, Skv\]",
        ),
        (
            HostArray(_SHAPE, "fp32", strides=(3 * 70 * 204, 70 * 204, 204, 1)),
            "rng_dump must be contiguous",
        ),
        (HostArray(_SHAPE, "fp32", device=None), "rng_dump must be in device memory"),
    ],
    ids=["dtype", "rank", "empty", "strided", "host"],
)
def test_dump_array_refusals(array, message):
    with pytest.raises(ValueError, match=message):
        _run(array)


def test_dump_overlapping_another_array_is_refused():
    rng_dump = HostArray(_SHAPE, "fp32")
    with pytest.raises(ValueError, match="rng_dump overlaps out"):
        _run(rng_dump, others={"out": rng_dump, "lse": None})


def test_dump_overlapping_the_device_seed_is_refused():
    rng_dump = HostArray(_SHAPE, "fp32")
    with pytest.raises(ValueError, match="rng_dump overlaps dropout_seed"):
        dump.check_dropout_dump(
            rng_dump, others={"dropout_offset": 11, "dropout_seed": rng_dump}
        )


def test_launch_with_a_seed_inside_the_dump_is_refused(monkeypatch):
    # prepare_dropout_dump checks its others; the seed given at launch time
    # is checked again, before anything is queued.
    launched = []
    monkeypatch.setattr(
        dump, "_dropout_dump_launcher", lambda arch: lambda *a, **k: launched.append(a)
    )
    rng_dump = HostArray(_SHAPE, "fp32")
    launch = dump.prepare_dropout_dump(rng_dump, arch="gfx942")
    seed = HostArray((1,), "i64")
    seed._data_ptr = rng_dump.info().data_ptr
    with pytest.raises(ValueError, match="^rng_dump overlaps dropout_seed "):
        launch(dropout_seed=seed, dropout_offset=11, dropout_p=0.25)
    assert launched == []


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dump_row_offset_is_formed_in_i64(arch):
    # B * Hq * Sq rows of Skv * 4 bytes pass 2 GiB at modest shapes.
    kernel = dump.build_attention_dropout_dump(
        dump.AttentionDropoutDumpSpec(), arch=arch
    )
    assert assert_i64_byte_offsets(unittest.TestCase(), kernel, "rng_dump") == 1


def test_dump_past_the_launch_grid_is_refused():
    rows = (1 << 32) // 256
    with pytest.raises(ValueError, match="beyond the launch grid"):
        dump.check_dropout_dump(HostArray((rows // 64, 64, 1, 1), "fp32"))
    dump.check_dropout_dump(HostArray((rows // 64 - 1, 64, 1, 1), "fp32"))


def test_dump_on_another_device_is_refused():
    with pytest.raises(ValueError, match="rng_dump and out must be on the same device"):
        _run(
            HostArray(_SHAPE, "fp32"), others={"out": HostArray((4,), "bf16", device=1)}
        )


def test_dump_of_another_mask_shape_is_refused():
    with pytest.raises(
        ValueError, match=r"rng_dump shape \(2, 3, 70, 203\) != the attention mask's"
    ):
        _run(HostArray(_SHAPE, "fp32"), mask_shape=(2, 3, 70, 204))
