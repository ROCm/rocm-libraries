# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU contracts for non-paged KV metadata and the tiled decode ABI."""

from dataclasses import fields, make_dataclass, replace
from importlib import import_module
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kernels.common.attention_kv_cache import KvTensorLayout, StridedKvCacheLayout
from kernels.common.attention_unified import tiled_3d_signatures
from rocke.core.golden_file import rerecord_hint, write_golden_json
from rocke.core.verify import verify
from rocke.tests.lanes import BUILD_VARIANT, TICKET, import_or_skip_until

from ._tiled_3d_binding_ir import lower_like_tiled_3d_binding

_TESTS = Path(__file__).resolve().parent
# The sha256 of each strided-KV parity config's LLVM IR, per flavor.
_STRIDED_KV_GOLDEN = _TESTS / "golden" / "attention_strided_kv_ir_sha256.json"
# Its name in the golden index, printed in its re-record command.
_STRIDED_KV_GOLDEN_NAME = "attention_strided_kv"
_STRIDED_KV_FLAVORS = ("llvm20", "llvm22", "llvm23")
_STRIDED_KV_CONFIGS = tuple(str(index) for index in range(14))


def _strided_kv_ir_sha256(flavor: str, config: str) -> str:
    """The sha256 of one strided-KV config's LLVM IR at ``flavor``, emitted the
    way the parity emitter runs: its own process, Python backend."""
    from rocke.assets import platform_parity_dir
    from rocke.tests.subprocess_launcher import rocke_subprocess_env

    env = rocke_subprocess_env(
        dict(os.environ, ROCKE_LLVM_FLAVOR=flavor, ROCKE_BACKEND="python"),
        python_paths=(platform_parity_dir(), _TESTS.parent),
    )
    data = subprocess.check_output(
        [
            sys.executable,
            str(_TESTS / "parity" / "attention_strided_kv_emit.py"),
            config,
        ],
        env=env,
    )
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("flavor", _STRIDED_KV_FLAVORS)
def test_attention_strided_kv_golden(flavor):
    golden = json.loads(_STRIDED_KV_GOLDEN.read_text())
    assert set(golden[flavor]) == set(_STRIDED_KV_CONFIGS), rerecord_hint(
        _STRIDED_KV_GOLDEN_NAME
    )
    drift = []
    for config, expected in golden[flavor].items():
        got = _strided_kv_ir_sha256(flavor, config)
        if got != expected:
            drift.append(f"{config}: {expected} -> {got}")
    assert not drift, (
        f"strided-KV IR drift vs golden ({flavor}):\n  "
        + "\n  ".join(drift)
        + "\n"
        + rerecord_hint(_STRIDED_KV_GOLDEN_NAME)
    )


@pytest.mark.parametrize("shape", [(3, 2, 65, 64), (2, 4, 17, 128), (1, 1, 1, 256)])
def test_contiguous_layout_arguments(shape):
    b, h, c, d = shape
    bshd = KvTensorLayout(shape, (c * h * d, d, h * d, 1))
    bhsd = KvTensorLayout(shape, (h * c * d, c * d, d, 1))
    args = StridedKvCacheLayout(bshd, bhsd).arguments()
    assert args["k_stride_token_bytes"] == h * d * 2
    assert args["v_stride_head_bytes"] == c * d * 2
    assert args["k_span_bytes"] == ((c - 1) * h * d + d) * 2
    assert args["v_span_bytes"] == c * d * 2
    assert bshd.storage_span_bytes == bhsd.storage_span_bytes == b * h * c * d * 2


def test_outer_padding_and_large_batch_offsets():
    layout = KvTensorLayout((2, 3, 65, 64), (1 << 32, 65 * 80, 80, 1))
    assert layout.arguments("k")["k_stride_batch_bytes"] == 1 << 33
    assert layout.head_span_bytes == (64 * 80 + 64) * 2


@pytest.mark.parametrize(
    "shape,strides,reason",
    [
        ((2, 2, 65, 64), (2 * 65 * 128, 65 * 128, 128, 2), "unit D"),
        ((2, 2, 65, 64), (2 * 65 * 64, 65 * 64, 63, 1), "alignment"),
        ((2, 2, 65, 64), (2 * 65 * 64, 64, 64, 1), "overlap"),
        ((2, 2, 65, 64), (-2 * 65 * 64, 65 * 64, 64, 1), "positive"),
        ((2, 2, 65, 64), (0, 65 * 64, 64, 1), "positive"),
        ((1, 1, 1 << 25, 64), (1 << 32, 1 << 31, 64, 1), "buffer-offset"),
        ((2, 2, 65, 64), (1 << 63, 65 * 64, 64, 1), "64-bit"),
    ],
)
def test_unsupported_layouts_decline(shape, strides, reason):
    with pytest.raises(ValueError, match=reason):
        KvTensorLayout(shape, strides)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_strided_segment_signature_and_identity(arch, dtype):
    module = import_module(f"kernels.{arch}.attention_tiled_3d")
    fields = dict(
        head_size=64,
        block_size=16,
        num_query_heads=4,
        num_kv_heads=2,
        dtype=dtype,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_segments=4,
    )
    paged = module.UnifiedAttention3DTiledSpec(**fields)
    strided = module.UnifiedAttention3DTiledSpec(**fields, kv_layout="strided")
    assert strided.kernel_name() == paged.kernel_name() + "_stridedkv"
    kernel = module.build_unified_attention_3d_tiled(strided, arch=arch)
    assert not verify(kernel)
    signature, _ = tiled_3d_signatures(arch, dtype, strided_kv=True)
    assert [p.name for p in kernel.params] == [p["name"] for p in signature]
    assert [p.type.name.replace(" ", "") for p in kernel.params] == [
        p["type"].replace(" ", "") for p in signature
    ]
    for kw in (
        dict(kv_storage_dtype="fp8e4m3"),
        dict(use_wide_kv_load=True),
        dict(use_i64_kv_addr=True),
    ):
        with pytest.raises(ValueError, match="strided KV requires"):
            module.UnifiedAttention3DTiledSpec(**fields, kv_layout="strided", **kw)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_strided_dispatch_is_exclusive(arch):
    from dataclasses import replace
    from dispatch.attention import (
        AttentionRequest,
        dispatch_attention,
        attention_candidates,
        attention_execution_candidates,
    )

    req = AttentionRequest(
        batch=3,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=1,
        seqlen_k=65,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        dtype="bf16",
        kv_layout="strided",
        target_ctas=8,
    )
    result = dispatch_attention(req)
    assert result.candidate.name == "attention_strided_decode"
    assert result.spec.kernel_spec.kv_layout == "strided"
    for candidates in (attention_candidates(), attention_execution_candidates()):
        assert [c.name for c in candidates if c.admits(req)[0]] == [
            "attention_strided_decode"
        ]
    for changes in (
        dict(seqlen_q=2),
        dict(mask_type=1),
        dict(use_fp8=True),
        dict(use_sinks=True),
        dict(arch="gfx1250"),
    ):
        assert not result.candidate.admits(replace(req, **changes))[0]
    assert not result.candidate.admits(replace(req, kv_layout="paged"))[0]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_strided_dispatch_pin_roundtrip(arch):
    from dispatch.attention import attention_tuning_spec, dispatch_attention

    req = _strided_request(arch)
    result = dispatch_attention(req)
    replay = dispatch_attention(result.request)
    assert replay.candidate is result.candidate
    assert replay.spec == result.spec
    assert replay.kernel_id == result.kernel_id
    assert result.request.tuning_id == "strided"
    assert result.request.tuning_knobs == ()
    assert attention_tuning_spec(req, "strided_decode", "strided") == result.spec


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "changes",
    [{"tuning_id": "missing"}, {"tuning_knobs": {"waves_per_eu": 3}}],
)
def test_strided_dispatch_rejects_unresolved_pins(arch, changes):
    from dispatch.attention import dispatch_attention
    from rocke.dispatch.core import PinRefused

    req = replace(
        _strided_request(arch),
        algorithm="strided_decode",
        spec_id="strided_decode",
        **changes,
    )
    with pytest.raises(PinRefused, match="tuning_id|tuning_knobs"):
        dispatch_attention(req)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("flavor", ["llvm20", "llvm22", "llvm23"])
@pytest.mark.parametrize("waves_per_eu", [None, 3])
def test_native_strided_builder_matches_python(arch, flavor, waves_per_eu, monkeypatch):
    from dataclasses import asdict

    engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)

    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
    module = import_module(f"kernels.{arch}.attention_tiled_3d")
    spec = module.UnifiedAttention3DTiledSpec(
        head_size=64,
        block_size=16,
        num_query_heads=4,
        num_kv_heads=2,
        dtype="fp16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_segments=4,
        num_seqs=3,
        kv_layout="strided",
        waves_per_eu=waves_per_eu,
    )
    expected = lower_like_tiled_3d_binding(spec, arch)
    actual = getattr(engine, f"{arch}_attention_tiled_3d_lower_llvm")(
        asdict(spec), arch
    )
    assert actual == expected


class _IntegerLikeMask:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def _strided_request(arch):
    from dispatch.attention import AttentionRequest

    return AttentionRequest(
        batch=3,
        nhead_q=8,
        nhead_k=2,
        seqlen_q=1,
        seqlen_k=65,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        dtype="bf16",
        kv_layout="strided",
        kv_block_size=32,
        target_ctas=8,
    )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("mask", [0, 1, 2])
def test_strided_mask_uses_integer_protocol(arch, mask):
    from dispatch.attention.strided_decode import make_candidate

    candidate = make_candidate()
    req = _strided_request(arch)
    ordinary = candidate.admits(replace(req, mask_type=mask))
    integer_like = candidate.admits(replace(req, mask_type=_IntegerLikeMask(mask)))
    assert integer_like == ordinary
    assert integer_like[0] == (mask != 1)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_strided_selection_uses_runtime_policy(arch, block_size, monkeypatch):
    from dispatch.attention import dispatch_attention
    from dispatch.attention.common import attention_problem
    from kernels.common import attention_unified as au

    req = replace(_strided_request(arch), kv_block_size=block_size)
    problem = attention_problem(req)
    # Off-device selection must not use the host's architecture policy.
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx1250")
    selected = dispatch_attention(req).spec
    segment, reduce = au._strided_3d_specs_from_problem(problem, arch=arch)
    assert (selected.kernel_spec, selected.reduce_spec) == (segment, reduce)
    assert segment.waves_per_eu is None
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: arch)
    paged = au._tiled_3d_spec_from_problem(problem, arch)
    assert segment == replace(
        paged,
        kv_layout="strided",
        use_wide_kv_load=False,
        use_i64_kv_addr=False,
        use_kv_lds_swizzle=False,
        use_wave_page_id_load=False,
    )
    explicit, explicit_reduce = au._strided_3d_specs_from_problem(
        replace(problem, waves_per_eu=3), arch=arch
    )
    assert explicit.waves_per_eu == explicit_reduce.waves_per_eu == 3


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_strided_dispatch_follows_the_kernel_gate(arch):
    """Head size and GQA ratio are the kernel's decision: dispatch admits a
    shape exactly when the strided runner's own 3D gate does."""
    from dispatch.attention.common import attention_problem
    from dispatch.attention.strided_decode import make_candidate
    from kernels.common import attention_unified as au

    candidate = make_candidate()
    for ratio in (*range(1, 17), 32):
        for head_size in (64, 96, 128, 192, 256):
            req = replace(
                _strided_request(arch),
                nhead_q=2 * ratio,
                hdim_q=head_size,
                hdim_v=head_size,
            )
            ok, why = au._explicit_path_supported(
                attention_problem(req), None, "3d", arch
            )
            assert candidate.admits(req) == (ok, "supported" if ok else why), (
                ratio,
                head_size,
            )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "changes",
    [
        dict(nhead_q=10),
        dict(nhead_q=12),
        dict(nhead_q=24),
        dict(hdim_q=192, hdim_v=192),
    ],
)
def test_strided_dispatch_admits_what_the_kernel_gate_admits(
    arch, changes, monkeypatch
):
    """GQA 5/6/12 and D192 reach the strided kernel through dispatch as soon
    as the kernel gate admits them; dispatch keeps no list of its own."""
    from dispatch.attention import dispatch_attention
    from dispatch.attention import strided_decode

    req = replace(_strided_request(arch), **changes)
    monkeypatch.setattr(
        strided_decode, "_explicit_path_supported", lambda *a: (True, "kernel ok")
    )
    result = dispatch_attention(req)
    assert result.candidate.name == "attention_strided_decode"
    segment = result.spec.kernel_spec
    assert segment.kv_layout == "strided"
    assert segment.head_size == req.hdim_q
    assert segment.num_query_heads == req.nhead_q


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_strided_dispatch_rejects_what_the_kernel_gate_rejects(arch, monkeypatch):
    from dispatch.attention import dispatch_attention
    from dispatch.attention import strided_decode

    req = _strided_request(arch)
    gate_calls = []

    def gate(problem, tuning_spec, kind, gate_arch):
        gate_calls.append((tuning_spec, kind, gate_arch))
        return False, "kernel declines this shape"

    monkeypatch.setattr(strided_decode, "_explicit_path_supported", gate)
    assert strided_decode.make_candidate().admits(req) == (
        False,
        "kernel declines this shape",
    )
    assert gate_calls == [(None, "3d", arch)]
    with pytest.raises(ValueError):
        dispatch_attention(req)


def _dense_decode_request(arch, **changes):
    return replace(_strided_request(arch), kv_layout="paged", layout="dense", **changes)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("tensor_layout", ["auto", "bshd", "bhsd"])
@pytest.mark.parametrize("mask", [0, 2])
def test_dense_decode_dispatches_to_strided(arch, tensor_layout, mask):
    """A single-row contiguous request takes the strided decode kernel with
    the spec a ``kv_layout='strided'`` request of the same shape gets."""
    from dispatch.attention import (
        attention_candidates,
        attention_execution_candidates,
        dispatch_attention,
    )

    req = _dense_decode_request(arch, tensor_layout=tensor_layout, mask_type=mask)
    result = dispatch_attention(req)
    assert result.candidate.name == "attention_strided_decode"
    strided = dispatch_attention(replace(_strided_request(arch), mask_type=mask))
    assert result.spec == strided.spec
    assert result.spec.kernel_spec.kv_layout == "strided"
    for candidates in (attention_candidates(), attention_execution_candidates()):
        assert [c.name for c in candidates if c.admits(req)[0]] == [
            "attention_strided_decode"
        ]
    replay = dispatch_attention(result.request)
    assert replay.candidate is result.candidate
    assert replay.spec == result.spec
    assert replay.kernel_id == result.kernel_id


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_decode_route_keeps_strided_limits(arch):
    from dispatch.attention.strided_decode import make_candidate

    candidate = make_candidate()
    req = _dense_decode_request(arch)
    assert candidate.admits(req)[0]
    for changes in (
        dict(seqlen_q=2),
        dict(mask_type=1),
        dict(use_sinks=True),
        dict(use_fp8=True),
        dict(layout="paged"),
        dict(layout="ragged"),
        dict(arch="gfx1250"),
    ):
        assert not candidate.admits(replace(req, **changes))[0], changes
    # Without the contiguous layout a paged request stays on the paged kernels.
    assert not candidate.admits(replace(req, layout="auto"))[0]


def _dense_decode_tensors(
    torch, order, *, batch=3, heads_q=8, heads_k=2, seqlen=65, dim=128
):
    def make(heads, rows):
        shape = (
            (batch, rows, heads, dim) if order == "bshd" else (batch, heads, rows, dim)
        )
        return torch.zeros(shape, dtype=torch.bfloat16)

    return {
        "q": make(heads_q, 1),
        "k": make(heads_k, seqlen),
        "v": make(heads_k, seqlen),
        "out": make(heads_q, 1),
    }


@pytest.mark.parametrize("order", ["bshd", "bhsd"])
def test_dense_decode_binding_passes_strided_torch_views(order, monkeypatch):
    """The production torch callers' kind: the binding hands torch tensors to
    the launcher as strided views of the caller's storage, with torch int32
    lengths it made itself. The launcher is replaced to capture what the
    binding passes it; the launch itself is the decode numerics' subject."""
    torch = import_or_skip_until("torch", TICKET)

    from dispatch.attention import dispatch_attention
    from kernels.common import attention_unified as au

    req = _dense_decode_request("gfx950", tensor_layout=order)
    result = dispatch_attention(req)
    tensors = _dense_decode_tensors(torch, order)
    calls = []
    monkeypatch.setattr(
        au, "run_unified_attention_torch", lambda **kw: calls.append(kw)
    )
    binding = result.candidate.bind_torch(result.request, result.spec, tensors)
    binding.launch()
    (call,) = calls
    assert call["kv_layout"] == "strided"
    assert call["block_table"] is None
    assert call["tuning_spec"] == result.spec
    for name in ("q", "out"):
        assert tuple(call[name].shape) == (3, 8, 128)
        assert call[name].data_ptr() == tensors[name].data_ptr()
    for name in ("k", "v"):
        view = call[name]
        assert tuple(view.shape) == (3, 2, 65, 128)
        assert view.data_ptr() == tensors[name].data_ptr()
        expected = tensors[name].transpose(1, 2) if order == "bshd" else tensors[name]
        assert view.stride() == expected.stride()
    assert call["cu_seqlens_q"].dtype == torch.int32
    assert call["cu_seqlens_q"].tolist() == [0, 1, 2, 3]
    assert call["seqused_k"].dtype == torch.int32
    assert call["seqused_k"].tolist() == [65, 65, 65]


def _dense_decode_stand_ins():
    """Host-only stand-ins for BSHD decode Q/K/V/O: the adapter's shape checks
    read only their descriptions."""
    from rocke.tests.host_arrays import HostArray

    return {
        "q": HostArray((3, 1, 8, 128), "bf16"),
        "k": HostArray((3, 65, 2, 128), "bf16"),
        "v": HostArray((3, 65, 2, 128), "bf16"),
        "out": HostArray((3, 1, 8, 128), "bf16"),
    }


def _with(name, shape):
    from rocke.tests.host_arrays import HostArray

    return lambda t: t.update({name: HostArray(shape, "bf16")})


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.pop("v"), "missing attention tensors: v"),
        (lambda t: t.update(seqused_k=t["q"]), "unsupported dense decode tensors"),
        (_with("k", (3, 64, 2, 128)), "k must have BSHD shape"),
        (_with("out", (2, 1, 8, 128)), "out must have the shape of q"),
        (_with("q", (3, 1, 4, 128)), "q shape must be"),
    ],
)
def test_dense_decode_binding_rejects_bad_tensors(mutate, match):
    from dispatch.attention import dispatch_attention

    req = _dense_decode_request("gfx950", tensor_layout="bshd")
    result = dispatch_attention(req)
    tensors = _dense_decode_stand_ins()
    mutate(tensors)
    with pytest.raises(ValueError, match=match):
        result.candidate.bind_torch(result.request, result.spec, tensors)


def test_dense_decode_binding_refuses_arrays_it_cannot_view():
    """The dense-layout adapter views the caller's arrays; an array it cannot
    view (here a host-only stand-in) is refused before any launch."""
    from dispatch.attention import dispatch_attention

    req = _dense_decode_request("gfx950", tensor_layout="bshd")
    result = dispatch_attention(req)
    tensors = _dense_decode_stand_ins()
    with pytest.raises(TypeError, match="strided_view failed - array=HostArray"):
        result.candidate.bind_torch(result.request, result.spec, tensors)


@pytest.mark.gpu
@pytest.mark.parametrize("order", ["bshd", "bhsd"])
def test_dense_decode_binding_views_device_arrays(order, monkeypatch):
    """The adapter on ``DeviceArray`` inputs: views of the caller's buffers and
    device metadata of the same kind. Allocates only (the launch is recorded),
    so any GPU runs it."""
    import numpy as np
    from dispatch.attention import dispatch_attention
    from kernels.common import attention_unified as au
    from rocke.runtime.device_array import DeviceArray, host_values
    from rocke.tests.gpu import current_device_arch

    current_device_arch()
    req = _dense_decode_request("gfx950", tensor_layout=order)
    result = dispatch_attention(req)

    def make(heads, rows):
        shape = (3, rows, heads, 128) if order == "bshd" else (3, heads, rows, 128)
        return DeviceArray.zeros(shape, "bf16")

    tensors = {"q": make(8, 1), "k": make(2, 65), "v": make(2, 65), "out": make(8, 1)}
    calls = []
    monkeypatch.setattr(
        au, "run_unified_attention_torch", lambda **kw: calls.append(kw)
    )
    result.candidate.bind_torch(result.request, result.spec, tensors).launch()
    (call,) = calls
    for name in ("q", "out"):
        assert call[name].shape == (3, 8, 128)
        assert call[name].data_ptr() == tensors[name].data_ptr()
    for name in ("k", "v"):
        view = call[name]
        assert view.shape == (3, 2, 65, 128)
        assert view.data_ptr() == tensors[name].data_ptr()
        expected = (
            (65 * 2 * 128, 128, 2 * 128, 1)
            if order == "bshd"
            else (
                2 * 65 * 128,
                65 * 128,
                128,
                1,
            )
        )
        assert view.stride() == expected
    assert call["kv_layout"] == "strided"
    assert call["block_table"] is None
    assert call["tuning_spec"] == result.spec
    for name, values in (("cu_seqlens_q", [0, 1, 2, 3]), ("seqused_k", [65, 65, 65])):
        assert isinstance(call[name], DeviceArray)
        assert call[name].dtype == "i32"
        np.testing.assert_array_equal(host_values(call[name]), values)


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1151", "gfx90a"])
def test_strided_spec_policy_rejects_other_arches(arch):
    from dispatch.attention.common import attention_problem
    from kernels.common import attention_unified as au

    problem = attention_problem(_strided_request("gfx942"))
    with pytest.raises(ValueError, match="targets gfx942/gfx950"):
        au._strided_3d_specs_from_problem(problem, arch=arch)


@pytest.fixture
def strided_binding_case():
    from dispatch.attention import dispatch_attention
    from dispatch.attention.common import attention_problem

    req = _strided_request("gfx942")
    result = dispatch_attention(req)
    tensors = {
        name: object() for name in ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k")
    }
    tensors["problem"] = attention_problem(req)
    return req, result, tensors


def test_strided_binding_scale_stream_and_unknown_options(
    strided_binding_case, monkeypatch
):
    from kernels.common import attention_unified as au

    req, result, tensors = strided_binding_case
    calls = []
    monkeypatch.setattr(
        au, "run_unified_attention_torch", lambda **kw: calls.append(kw)
    )
    bind = result.candidate.bind_torch
    binding = bind(req, result.spec, tensors, softmax_scale=0.25, stream=17)
    binding.launch()
    binding.launch(softmax_scale=0.5, stream=19)
    assert [(c["softmax_scale"], c["stream"]) for c in calls] == [(0.25, 17), (0.5, 19)]
    for kw in ({"softcap": 1.0}, {"softmax_sclae": 0.5}, {"backend": "auto"}):
        with pytest.raises(TypeError):
            bind(req, result.spec, tensors, **kw)
        with pytest.raises(TypeError):
            binding.launch(**kw)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "problem", [False, 0, {}, "", [], True, 1, "invalid", object()]
)
def test_strided_binding_rejects_invalid_problem_type(strided_binding_case, problem):
    req, result, tensors = strided_binding_case
    with pytest.raises(TypeError, match="must be a UnifiedAttentionProblem"):
        result.candidate.bind_torch(req, result.spec, {**tensors, "problem": problem})


@pytest.mark.parametrize("mode", ["omitted", "none", "explicit"])
def test_strided_binding_problem_default_and_identity(
    strided_binding_case, monkeypatch, mode
):
    from kernels.common import attention_unified as au

    req, result, tensors = strided_binding_case
    expected = tensors.pop("problem")
    if mode == "none":
        tensors["problem"] = None
    elif mode == "explicit":
        tensors["problem"] = expected
    calls = []
    monkeypatch.setattr(
        au, "run_unified_attention_torch", lambda **kw: calls.append(kw)
    )
    binding = result.candidate.bind_torch(req, result.spec, tensors)
    binding.launch()
    assert len(calls) == 1
    assert calls[0]["problem"] == expected
    if mode == "explicit":
        assert calls[0]["problem"] is expected


@pytest.mark.parametrize("extra", ["sinks", "alibi_slopes", "qq_bias", "bias"])
def test_strided_binding_rejects_unconsumed_tensors(strided_binding_case, extra):
    req, result, tensors = strided_binding_case
    with pytest.raises(ValueError, match="unsupported strided decode tensors"):
        result.candidate.bind_torch(req, result.spec, {**tensors, extra: object()})


@pytest.mark.parametrize(
    "changes",
    [
        {"sliding_window": 17},
        {"softcap": 1.0},
        {"use_sinks": True},
        {"use_alibi": True},
        {"use_qq_bias": True},
    ],
)
def test_strided_binding_rejects_problem_semantic_mismatch(
    strided_binding_case, changes
):
    req, result, tensors = strided_binding_case
    tensors["problem"] = replace(tensors["problem"], **changes)
    with pytest.raises(ValueError):
        result.candidate.bind_torch(req, result.spec, tensors)


@pytest.mark.parametrize(
    "component,changes",
    [
        ("kernel_spec", {"sliding_window": 17}),
        ("kernel_spec", {"has_softcap": True}),
        ("kernel_spec", {"head_size": 64}),
        ("kernel_spec", {"num_seqs": 2}),
        ("kernel_spec", {"kv_layout": "paged"}),
        ("kernel_spec", {"use_sinks": True}),
        ("reduce_spec", {"num_segments": 32}),
        ("reduce_spec", {"dtype": "fp16"}),
        ("reduce_spec", {"num_query_heads": 4}),
    ],
)
def test_strided_runtime_rejects_incoherent_specs(
    strided_binding_case, monkeypatch, component, changes
):
    from kernels.common import attention_unified as au

    _, result, tensors = strided_binding_case
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    spec = replace(
        result.spec, **{component: replace(getattr(result.spec, component), **changes)}
    )

    class DeviceAccessMustComeLater:
        @property
        def device(self):
            raise AssertionError("q.device inspected before strided spec validation")

    tensors["q"] = DeviceAccessMustComeLater()
    # Validate before inspecting device tensors or compiling/launching a kernel.
    with pytest.raises(ValueError, match="disagrees"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            tuning_spec=spec,
            kv_layout="strided",
        )


def test_strided_lse_refusal_precedes_q_device_access(
    strided_binding_case, monkeypatch
):
    from kernels.common import attention_unified as au

    _, _, tensors = strided_binding_case
    tensors["problem"] = replace(tensors["problem"], emit_lse=True)

    class DeviceAccessMustComeLater:
        @property
        def device(self):
            raise AssertionError("q.device inspected before strided LSE refusal")

    tensors["q"] = DeviceAccessMustComeLater()
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    with pytest.raises(NotImplementedError, match="LSE output"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            lse=object(),
            kv_layout="strided",
        )


def test_additive_bias_does_not_normalize_q_without_device(
    strided_binding_case, monkeypatch
):
    from kernels.common import attention_unified as au

    _, _, tensors = strided_binding_case
    tensors["problem"] = replace(tensors["problem"], use_additive_bias=True)
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    # A Q that is not a device array is refused, not let past the device check.
    with pytest.raises(TypeError, match="array_info failed - array=object"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            additive_bias=object(),
            additive_bias_sq_stride=0,
            kv_layout="paged",
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"k_scale": 2.0},
        {"v_scale": 0.5},
        {"out_scale": 0.5},
        {"softcap": 1.0},
    ],
)
def test_strided_runtime_rejects_ignored_scaling(
    strided_binding_case, monkeypatch, overrides
):
    from kernels.common import attention_unified as au

    _, result, tensors = strided_binding_case
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    with pytest.raises(ValueError, match="scaling|softcap"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            tuning_spec=result.spec,
            kv_layout="strided",
            **{"softcap": 0, **overrides},
        )


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1151", "gfx90a"])
def test_strided_runtime_rejects_other_launch_arches(
    strided_binding_case, monkeypatch, arch
):
    from kernels.common import attention_unified as au

    _, _, tensors = strided_binding_case
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: arch)
    with pytest.raises(ValueError, match="targets gfx942/gfx950"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            kv_layout="strided",
        )


@pytest.mark.parametrize(
    "spec_arch,live_arch", [("gfx942", "gfx950"), ("gfx950", "gfx942")]
)
def test_strided_runtime_rejects_spec_arch_mismatch(
    strided_binding_case, monkeypatch, spec_arch, live_arch
):
    from kernels.common import attention_unified as au

    _, result, tensors = strided_binding_case
    spec = replace(result.spec, arch=spec_arch)
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: live_arch)
    with pytest.raises(ValueError, match="tuning spec targets"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            tuning_spec=spec,
            kv_layout="strided",
        )


@pytest.mark.parametrize("missing", ["kv_layout", "kv_storage_dtype"])
def test_strided_runtime_rejects_missing_semantic_field(
    strided_binding_case, monkeypatch, missing
):
    from kernels.common import attention_unified as au

    _, result, tensors = strided_binding_case
    segment = result.spec.kernel_spec
    values = {
        f.name: getattr(segment, f.name) for f in fields(segment) if f.name != missing
    }
    malformed_type = make_dataclass(
        "MissingSemanticField", [(name, object) for name in values], frozen=True
    )
    spec = replace(result.spec, kernel_spec=malformed_type(**values))
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    with pytest.raises(ValueError, match=f"missing {missing}"):
        au.run_unified_attention_torch(
            **tensors,
            block_table=None,
            softmax_scale=0.125,
            softcap=0,
            tuning_spec=spec,
            kv_layout="strided",
        )


@pytest.mark.parametrize(
    "arch,path", [("gfx942", "2d"), ("gfx950", "2d"), ("gfx1250", "3d")]
)
def test_paged_runtime_accepts_specs_without_layout(arch, path, monkeypatch):
    from dispatch.attention.common import AttentionTuningSpec, attention_problem
    from kernels.common import attention_unified as au

    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: arch)
    problem = attention_problem(
        replace(
            _strided_request(arch), kv_layout="paged", hdim_q=64, hdim_v=64, nhead_q=16
        )
    )
    factory = (
        au._tiled_3d_spec_from_problem if path == "3d" else au._tiled_spec_from_problem
    )
    kernel = factory(problem, arch)
    assert not hasattr(kernel, "kv_layout")
    spec = AttentionTuningSpec(
        path=path,
        arch=arch,
        builder_kind=f"tiled_{path}",
        compile_backend="llvm",
        candidate_name="paged_compatibility",
        tuning_id="paged_compatibility",
        kernel_spec=kernel,
        num_kv_blocks=1,
    )
    calls = []

    def stop_before_launch(problem, tuning_spec, kind, arch):
        calls.append((tuning_spec.kernel_spec, kind))
        return False, "paged contract reached"

    monkeypatch.setattr(au, "_explicit_path_supported", stop_before_launch)
    # Exercise the public runtime boundary with real paged-only spec classes;
    # stop at support checking before any device access or compilation.
    with pytest.raises(NotImplementedError, match="paged contract reached"):
        au.run_unified_attention_torch(
            problem=problem,
            q=object(),
            k=SimpleNamespace(shape=(1,)),
            v=object(),
            out=object(),
            cu_seqlens_q=object(),
            seqused_k=object(),
            block_table=SimpleNamespace(shape=(3, 1)),
            softmax_scale=0.125,
            softcap=0,
            tuning_spec=spec,
        )
    assert calls == [(kernel, path)]


if __name__ == "__main__":
    # Runs as a module (it imports a sibling relatively), from rocke/library:
    #   python -m tests.test_strided_kv_decode --write
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.test_strided_kv_decode --write")
    write_golden_json(
        _STRIDED_KV_GOLDEN,
        {
            flavor: {
                config: _strided_kv_ir_sha256(flavor, config)
                for config in _STRIDED_KV_CONFIGS
            }
            for flavor in _STRIDED_KV_FLAVORS
        },
    )
    print(f"wrote {_STRIDED_KV_GOLDEN}")
