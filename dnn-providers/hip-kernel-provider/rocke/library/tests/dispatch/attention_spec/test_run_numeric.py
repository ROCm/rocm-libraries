# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``run()`` on a GPU: every example spec launches and matches the reference.

Each example runs with ``check=True`` against the float64 reference
(``rocke.numeric.sdpa_reference``):

- a decode spec (``Sq = 1``) at its own (production) size: its reference is
  cheap;
- any other spec shrunk (batch <= 2, sequences cut to the shortest length,
  from 384 up, at which ``explain`` still selects the same kernel; varlen keeps
  its sequences unequal), and at its own size it must launch and give finite
  outputs. Full-size prefill references would take minutes per spec on the
  host.

Paged specs go through ``run``'s shuffled block table, so the check covers the
kernels' block-table indirection.

A direction the device's dispatcher declines, or that ``run`` cannot launch yet
(:class:`run.NotRunnable`), is skipped with the reason (``-rs`` lists them) only
where :data:`EXPECTED_SKIPS` lists it for the arch; anything else fails. On an
arch the table does not list, every skip is allowed (its coverage is unknown).
``test_kernel_abis`` launches the packings the examples do not reach (FP8 K / V,
bhsd, explicit padded strides (forward and backward), additive bias, paged
training (forward and the paged backward), sinks, expert-pinned
dense kernels with and without LSE, and pinned tuned unified kernels), per arch from :data:`ABI_CASES`: gfx950, gfx942 (FP8 K / V
stored as e4m3 FNUZ), and the RDNA WMMA kernels on gfx1151 /
gfx1150 (FP8 K / V, bhsd, sinks, ragged and paged prefill with LSE, two-sided
and top-left windows, ALiBi under bottom-right and no mask). No CI lane builds rocKE yet, so none runs this file; once CI builds
rocKE, the gfx942 pull-request lane runs the gfx942 cases (``TESTING.md``), and
no pull-request lane tests gfx950.

Enrolled in ``rocke_library_gpu_pytest`` (``tests/ctest_lists.cmake``). On
gfx950 every test, the full-size decode checks included, stays well under the
entry's per-test limit.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from pathlib import Path

from dispatch.attention_spec import load_spec, load_spec_list
from dispatch.attention_spec.explain import explain
from dispatch.attention_spec.run import NotRunnable
from dispatch.attention_spec.spec import SeqLen, Target, Varlen


def _device_arch() -> str | None:
    """Device 0's canonical arch, ``None`` without a device. Unlike
    ``target.detected_arch`` it lets a broken runtime raise, so a broken GPU
    lane fails instead of skipping."""
    from rocke.runtime.hip_module import get_device_arch

    arch = get_device_arch()
    return Target(arch=arch).arch if arch else None


_ARCH = _device_arch()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_ARCH is None, reason="needs a HIP device"),
]

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)

# Per arch, the examples allowed to skip (a direction declined, or not run
# yet), and why.
EXPECTED_SKIPS = {
    "gfx950": {"softcap_sinks": "no gfx950 forward kernel serves softcap"},
    "gfx942": {"softcap_sinks": "no gfx942 forward kernel serves softcap"},
    # gfx1151 serves and runs every example (softcap and sinks included).
    "gfx1151": {},
    # gfx1150 runs every forward, but the backward does not target it
    # (``_attention_bwd_caps.BWD_ARCHES``).
    "gfx1150": dict.fromkeys(
        ("bwd_dense", "bwd_varlen", "train_step", "graph_train"),
        "gfx1150 has no backward kernel",
    ),
}

_SEQ_STEPS = (384, 512, 768, 1024)
_MAX_BATCH = 2
_MAX_VARLEN_SEQS = 3


def _examples():
    out = []
    for path in sorted(EXAMPLES.glob("*.json")):
        if path.name.startswith("request_"):
            continue
        if path.name.startswith("spec_list"):
            out += [(f"{path.stem}:{s.id}", s) for s in load_spec_list(path).specs]
        else:
            out.append((path.stem, load_spec(path)))
    return out


def _request_examples():
    from dispatch.attention_spec.request_input import load_request

    return [
        (path.stem, load_request(path))
        for path in sorted(EXAMPLES.glob("request_*.json"))
    ]


CASES = _examples()
REQUEST_CASES = _request_examples()


def _selection(spec) -> dict:
    """What ``explain`` selects per direction on the device's arch."""
    out = {}
    for direction, info in explain(spec, arch=_ARCH).items():
        sel = info.get("selected", {}) if info["supported"] else {}
        out[direction] = (
            info["supported"],
            sel.get("candidate"),
            sel.get("path"),
            sel.get("kernel"),
        )
    return out


def _scaled(lens, longest: int) -> tuple[int, ...]:
    """``lens`` scaled down so the longest is at most ``longest`` (still unequal)."""
    factor = min(1.0, longest / max(lens))
    return tuple(max(1, int(n * factor)) for n in lens)


def _at(spec, longest: int):
    """``spec`` with sequences at most ``longest`` and batch at most 2."""
    if spec.varlen is not None:
        q = _scaled(spec.varlen.seq_lens_q[:_MAX_VARLEN_SEQS], longest)
        kv = spec.varlen.seq_lens_kv
        kv = None if kv is None else _scaled(kv[: len(q)], longest)
        return dataclasses.replace(spec, varlen=Varlen(seq_lens_q=q, seq_lens_kv=kv))
    seq = spec.seq_len
    sq = min(seq.q, longest)
    skv = sq if seq.q == seq.kv else min(int(seq.kv), longest)
    mask = spec.mask
    if mask.left is not None and mask.left >= skv:
        mask = dataclasses.replace(mask, left=max(1, skv // 4))
    return dataclasses.replace(
        spec,
        batch=min(spec.batch, _MAX_BATCH),
        seq_len=SeqLen(q=sq, kv=skv),
        mask=mask,
    )


def _is_decode(spec) -> bool:
    return spec.varlen is None and spec.seq_len.q == 1


def _checked_size(spec):
    """The spec ``check`` runs: a decode spec as is, any other the smallest
    :func:`_at` that keeps the full-size selection (asserted)."""
    if _is_decode(spec):
        return spec
    want = _selection(spec)
    for longest in _SEQ_STEPS:
        small = _at(spec, longest)
        if _selection(small) == want:
            return small
    pytest.fail(
        f"no shrunk size up to {_SEQ_STEPS[-1]} keeps the selection {want} on "
        f"{_ARCH}; check this spec at full size or add a step"
    )


def _skip_or_fail(name: str, why: str):
    allowed = EXPECTED_SKIPS.get(_ARCH)
    if allowed is None or name.split(":")[-1] in allowed:
        pytest.skip(why)
    pytest.fail(f"{name} is expected to run on {_ARCH}: {why}")


def _run(name, spec, **kw):
    from dispatch.attention_spec.run import run

    for direction, info in explain(spec, arch=_ARCH).items():
        if not info["supported"]:
            _skip_or_fail(
                name, f"{direction} declined on {_ARCH}: {info['reason'][:200]}"
            )
    try:
        return run(spec, **kw)
    except NotRunnable as exc:
        _skip_or_fail(name, f"run() cannot launch it yet: {exc}")


_OUTPUTS = {"fwd": ("out", "lse"), "bwd": ("dq", "dk", "dv")}


def _assert_passed(name, results):
    for direction, res in results.items():
        assert res.passed, (
            f"{name} [{direction}] {res.candidate} path={res.path}: "
            f"{'; '.join(res.problems)} (max_abs {dict(res.max_abs)}, tolerance "
            f"{dict(res.tolerance)})"
        )


@pytest.mark.parametrize("name, spec", CASES, ids=[n for n, _ in CASES])
class TestExamples:
    def test_full_size_launches_and_is_finite(self, name, spec):
        if _is_decode(spec):
            pytest.skip("checked at full size by test_matches_the_reference")
        for direction, res in _run(name, spec).items():
            for out in _OUTPUTS[direction]:
                values = res.outputs.get(out)
                if values is None:
                    continue
                if out == "lse":  # an empty row's LSE is -inf by contract
                    values = values[~np.isneginf(values)]
                assert np.isfinite(values).all(), f"{name} [{direction}] {out}"

    def test_matches_the_reference(self, name, spec):
        _assert_passed(name, _run(name, _checked_size(spec), check=True))


@pytest.mark.parametrize("name, doc", REQUEST_CASES, ids=[n for n, _ in REQUEST_CASES])
def test_request_examples_match_the_reference(name, doc):
    """Form B example documents launch on their pinned arch and pass ``--check``."""
    from dispatch.attention_spec.run import run

    target_arch = doc.fwd.request.arch if doc.fwd is not None else doc.bwd.request.arch
    if target_arch and target_arch != _ARCH:
        pytest.skip(f"{name} targets {target_arch}, device is {_ARCH}")
    if doc.fwd is not None and doc.fwd.request.seqlen_q == 1:
        _assert_passed(name, run(doc, check=True))
        return
    # Large training example: verify finite launch at full size, then check a shrunk copy.
    for direction, res in run(doc).items():
        for out in _OUTPUTS[direction]:
            values = res.outputs.get(out)
            if values is None:
                continue
            if out == "lse":
                values = values[~np.isneginf(values)]
            assert np.isfinite(values).all(), f"{name} [{direction}] {out}"
    # Shrink the companion Form A spec and tailor it to Form B for float64 reference check.
    from dispatch.attention_spec.request_input import load_request, request_document
    from dispatch.attention_spec.tailor import tailor

    base_name = name.removeprefix("request_")
    small_spec = _checked_size(load_spec(EXAMPLES / f"{base_name}.json"))
    small_doc = load_request(
        request_document(tailor(small_spec, arch=_ARCH, num_cus=256), spec=small_spec)
    )
    _assert_passed(name, run(small_doc, check=True))


@pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="the general backward's arches"
)
def test_a_backward_with_distinct_k_and_v_heads_matches_the_reference():
    """Form B ``h_k != h_v``: V / dV carry their own head count."""
    from dispatch.attention_spec.request_input import load_request
    from dispatch.attention_spec.run import run

    doc = {
        "schema_version": 1,
        "id": "bwd-split-heads",
        "request": {
            "bwd": {
                "type": "AttnBwdRequest",
                "arch": _ARCH,
                "fields": {
                    "b": 2, "h_q": 8, "h_k": 2, "h_v": 4, "s_q": 128,
                    "s_kv": 192, "d_qk": 128, "d_v": 128, "dtype": "bf16",
                    "right_bound": 0, "bottom_right": True,
                    "scale": 0.08838834764831843,
                },
            }
        },
    }  # fmt: skip
    results = run(load_request(doc), check=True)
    assert results["bwd"].outputs["dv"].shape[1] == 4  # bhsd
    _assert_passed("bwd_split_heads", results)


@pytest.mark.skipif(_ARCH != "gfx950", reason="the gfx950 unified kernels take a bias")
def test_a_form_b_forward_bias_matches_the_reference():
    """Form B ``use_attn_bias``: ``run`` draws a full fp32 bias."""
    from dispatch.attention_spec.request_input import load_request, request_document
    from dispatch.attention_spec.run import run
    from dispatch.attention_spec.tailor import tailor

    spec = load_spec(dict(_BASE, bias={}))
    doc = load_request(
        request_document(tailor(spec, arch=_ARCH, num_cus=256), spec=spec)
    )
    assert doc.fwd.request.use_attn_bias
    _assert_passed("form_b_bias", run(doc, check=True))


@pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="the general backward's arches"
)
def test_a_packed_qkv_backward_matches_the_reference():
    """``packed_qkv``: Q / K / V and dQ / dK / dV are views of shared buffers."""
    from dispatch.attention_spec.run import run

    body = {k: v for k, v in _BASE.items() if k != "fwd"}
    spec = load_spec(dict(body, heads={"q": 8}, layout="packed_qkv", bwd={}))
    _assert_passed("packed_qkv_bwd", run(spec, check=True))


@pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="the unified backward's arches"
)
def test_an_exported_paged_backward_runs_unedited():
    """``tailor`` -> ``request_document`` -> ``run`` for a varlen paged
    backward: the exported pool has the zero page the shorter row needs."""
    from dispatch.attention_spec.request_input import load_request, request_document
    from dispatch.attention_spec.run import run
    from dispatch.attention_spec.tailor import tailor

    body = {k: v for k, v in _BASE.items() if k not in ("fwd", "batch", "seq_len")}
    spec = load_spec(
        dict(
            body,
            layout="bshd",
            varlen={"seq_lens_q": [30, 64], "seq_lens_kv": [100, 180]},
            kv_cache={"paged": True, "page_size": 64},
            bwd={},
        )
    )
    doc = load_request(
        request_document(tailor(spec, arch=_ARCH, num_cus=256), spec=spec)
    )
    _assert_passed("form_b_paged_bwd", run(doc, check=True))


def test_a_training_step_feeds_forward_into_backward():
    """A spec with both blocks runs backward on the forward's own O and LSE."""
    name, spec = next((n, s) for n, s in CASES if set(s.directions) == {"fwd", "bwd"})
    results = _run(name, _checked_size(spec), check=True)
    assert np.array_equal(results["bwd"].outputs["lse"], results["fwd"].outputs["lse"])
    _assert_passed(name, results)


def test_caller_inputs_are_used():
    """Given ``q`` / ``k`` / ``v`` are what the kernel reads (rounded to bf16)."""
    from dispatch.attention_spec.run import logical_shapes

    spec = load_spec(
        {
            "schema_version": 1, "dtype": "bf16", "batch": 1,
            "heads": {"q": 8, "kv": 2}, "seq_len": {"q": 128}, "head_dim": 128,
            "mask": "causal", "fwd": {},
        }
    )  # fmt: skip
    shapes = logical_shapes(spec)
    rng = np.random.default_rng(3)
    tensors = {n: rng.standard_normal(shapes.shape(n)) for n in ("q", "k", "v")}
    results = _run("caller_inputs", spec, tensors=tensors, check=True)
    assert np.allclose(results["fwd"].outputs["q"], tensors["q"], atol=2e-2)
    _assert_passed("caller_inputs", results)


_BASE = {
    "schema_version": 1, "dtype": "bf16", "batch": 2, "heads": {"q": 8, "kv": 2},
    "seq_len": {"q": 256}, "head_dim": 128, "mask": "causal", "fwd": {},
}  # fmt: skip
_DECODE = {"seq_len": {"q": 1, "kv": 2048}, "kv_cache": {"paged": True}}
_LSE = {"fwd": {"lse": True}}


def _row_padded(h, seq, d, pad=8):
    row = d + pad
    return [h * (seq + 1) * row, (seq + 1) * row, row, 1]


# _BASE's operands in explicit (b, h, s, d) strides, every row padded
_STRIDED = {
    "layout": {
        "strides": {
            "q": _row_padded(8, 256, 128),
            "k": _row_padded(2, 256, 128),
            "v": _row_padded(2, 256, 128),
            "o": _row_padded(8, 256, 128),
        }
    }
}


def _dense(algorithm, spec_id, **over):
    return {"expert": {"algorithm": algorithm, "spec_id": spec_id}, **over}


def _tuned(spec_id, **over):
    return {"expert": {"algorithm": "unified_tuning", "spec_id": spec_id}, **over}


# Per arch, (id, overrides, expected fwd (path, algorithm, candidate)) for the
# packings the examples do not reach; ``None`` checks the numbers only. The
# unified kernels decline sinks with an LSE output, so the sinks cases have none.
ABI_CASES = {
    "gfx950": (
        ("fp8_kv_decode", {**_DECODE, "fp8": {"kv": True}}, None),
        ("bhsd_prefill", {"layout": "bhsd", **_LSE}, None),
        ("strided_train", {**_STRIDED, "fwd": None, "bwd": {}}, None),
        ("paged_train",
         {"seq_len": {"q": 256, "kv": 512}, "kv_cache": {"paged": True, "page_size": 64},
          "bwd": {}}, None),
        ("paged_varlen_train",
         {"varlen": {"seq_lens_q": [100, 256], "seq_lens_kv": [300, 512]},
          "kv_cache": {"paged": True, "page_size": 64}, "bwd": {}}, None),
        ("sinks_prefill", {"sinks": True}, None),
        ("sinks_decode", {**_DECODE, "sinks": True}, None),
        ("dense_pinned", _dense("attention_dense_grid", "gfx950_dense_grid"),
         ("dense", "attention_dense_grid", "attention_gfx950_dense_grid")),
        ("dense_pinned_lse",
         _dense("attention_dense_grid", "gfx950_dense_grid", **_LSE),
         ("dense", "attention_dense_grid", "attention_gfx950_dense_grid")),
        ("bias_full", {"bias": {}}, None),
        ("bias_padding",
         {"bias": {"broadcast": "per_batch"}, "inputs": {"bias_key_lengths": [200, 256]}},
         None),
        ("dense_pinned_bias",
         _dense("attention_dense_grid", "gfx950_dense_grid", bias={"broadcast": "per_head"}),
         ("dense", "attention_dense_grid", "attention_gfx950_dense_grid")),
        ("tuned_2d_pinned", _tuned("gfx950_u2d_narrow_nw4_mw16_t1xb_llvm"),
         ("2d", "unified_tuning", "attention_gfx950_u2d_narrow_nw4_mw16_t1xb_llvm")),
        ("tuned_3d_pinned", _tuned("gfx950_u3d_splitkv_seg128_t1xb", **_DECODE),
         ("3d", "unified_tuning", "attention_gfx950_u3d_splitkv_seg128_t1xb")),
    ),
    "gfx942": (
        ("fp8_kv_decode", {**_DECODE, "fp8": {"kv": True}}, None),
        ("bhsd_prefill", {"layout": "bhsd", **_LSE}, None),
        ("strided_train", {**_STRIDED, "fwd": None, "bwd": {}}, None),
        ("paged_train",
         {"seq_len": {"q": 256, "kv": 512}, "kv_cache": {"paged": True, "page_size": 64},
          "bwd": {}}, None),
        ("paged_varlen_train",
         {"varlen": {"seq_lens_q": [100, 256], "seq_lens_kv": [300, 512]},
          "kv_cache": {"paged": True, "page_size": 64}, "bwd": {}}, None),
        ("sinks_prefill", {"sinks": True}, None),
        ("sinks_decode", {**_DECODE, "sinks": True}, None),
        ("dense_pinned", _dense("attention_dense", "gfx942_dense", mask="none"),
         ("dense", "attention_dense", "attention_gfx942_dense")),
        ("dense_pinned_lse",
         _dense("attention_dense", "gfx942_dense", mask="none", **_LSE),
         ("dense", "attention_dense", "attention_gfx942_dense")),
        ("dense_pinned_bias",
         _dense("attention_dense", "gfx942_dense", mask="none", bias={}),
         ("dense", "attention_dense", "attention_gfx942_dense")),
        ("tuned_2d_pinned", _tuned("gfx942_u2d_narrow_nw4_mw16_t1xb_llvm"),
         ("2d", "unified_tuning", "attention_gfx942_u2d_narrow_nw4_mw16_t1xb_llvm")),
        ("tuned_3d_pinned", _tuned("gfx942_u3d_splitkv_seg128_t1xb", **_DECODE),
         ("3d", "unified_tuning", "attention_gfx942_u3d_splitkv_seg128_t1xb")),
    ),
}  # fmt: skip
_RDNA_ABI = (
    ("fp8_kv_prefill", {"fp8": {"kv": True}}, None),
    ("fp8_kv_decode", {**_DECODE, "fp8": {"kv": True}}, None),
    ("bhsd_prefill", {"layout": "bhsd", **_LSE}, None),
    ("strided_prefill_lse", {**_STRIDED, **_LSE}, None),
    ("sinks_prefill", {"sinks": True}, None),
    ("sinks_decode", {**_DECODE, "sinks": True}, None),
    ("paged_prefill_lse",
     {"seq_len": {"q": 256, "kv": 512}, "kv_cache": {"paged": True}, **_LSE}, None),
    ("ragged_prefill_lse",
     {"varlen": {"seq_lens_q": [200, 56], "seq_lens_kv": [200, 300]}, **_LSE}, None),
    ("window_two_sided",
     {"mask": {"type": "sliding_window", "left": 64, "right": 16}}, None),
    ("causal_top_left",
     {"seq_len": {"q": 128, "kv": 256}, "mask": {"type": "causal", "align": "top_left"}},
     None),
    ("alibi_prefill", {"seq_len": {"q": 256, "kv": 384}, "alibi": True}, None),
    ("alibi_decode", {**_DECODE, "alibi": True}, None),
    ("alibi_no_mask", {"mask": "none", "alibi": True}, None),
    ("bias_prefill", {"bias": {"broadcast": "per_head"}}, None),
    ("bias_paged_decode", {**_DECODE, "bias": {"dtype": "bf16"}}, None),
)  # fmt: skip
ABI_CASES["gfx1151"] = ABI_CASES["gfx1150"] = _RDNA_ABI
_ABI = ABI_CASES.get(_ARCH, ())


def _abi_body(overrides) -> dict:
    """``_BASE`` with ``overrides`` (``None`` drops a key); a varlen case drops
    the fixed lengths."""
    body = {k: v for k, v in dict(_BASE, **overrides).items() if v is not None}
    if "varlen" in overrides:
        body.pop("batch"), body.pop("seq_len")
    return body


@pytest.mark.skipif(not _ABI, reason=f"no ABI cases for {_ARCH}")
@pytest.mark.parametrize("name, overrides, expected", _ABI, ids=[c[0] for c in _ABI])
def test_kernel_abis(name, overrides, expected):
    """Each tensor packing ``run`` builds matches the reference on silicon, on
    the kernel the case pins (a pin ``run`` ignored would fail here), and its
    launch can be timed (re-launched with the kernel cache the check filled)."""
    from dispatch.attention_spec.run import run

    spec = load_spec(_abi_body(overrides))
    results = run(spec, check=True, iters=1, warmup=1)
    for direction, res in results.items():
        assert res.us is not None and res.us > 0, (name, direction)
    fwd = results.get("fwd")
    if expected is not None:
        assert (fwd.path, fwd.algorithm, fwd.candidate) == expected, fwd
    if spec.fwd is not None and spec.fwd.lse:
        assert "lse" in fwd.max_abs
    _assert_passed(name, results)


def test_timing_reports_one_sample_per_batch():
    """``iters`` / ``batches`` reach the timer: one positive sample per batch,
    ``us`` their median after the first is dropped. A spec the device cannot
    run takes the file's skip path, as the examples do."""
    spec = load_spec(dict(_BASE, seq_len={"q": 128}))
    res = _run("timing", spec, iters=2, warmup=1, batches=2)["fwd"]
    assert len(res.samples_us) == 2
    assert all(t > 0 for t in res.samples_us)
    assert res.us == res.samples_us[1]


@pytest.mark.parametrize(
    "name, overrides",
    [("train", {"seq_len": {"q": 128}, "bwd": {}}), ("decode", _DECODE)],
    ids=["train", "decode"],
)
def test_graph_timing_replays_a_captured_graph(name, overrides):
    """``timing="graph"`` captures each direction's launches (the split-KV
    decode prepares its execution on the capture stream) and times replays."""
    spec = load_spec(dict(_BASE, **overrides))
    for direction, res in _run(
        f"graph_{name}", spec, check=True, iters=4, warmup=1, batches=2,
        timing="graph",
    ).items():  # fmt: skip
        assert len(res.samples_us) == 2 and all(t > 0 for t in res.samples_us)
        assert res.us == res.samples_us[1], direction
        _assert_passed(f"graph_{name}", {direction: res})
