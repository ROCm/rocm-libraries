# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""GPU backward-routing parity tests for SDPA.

Covers every GPU backward-routing scenario except the real HF attention
layers (``test_sdpa_bwd_hf.py``), the training-step gate
(``test_training_gate.py``) and autocast (``test_sdpa_autocast.py``). Like
``test_parity.py``, every test here is marked ``gpu`` and auto-skipped by
``conftest.py`` unless a wired provider + HIP device is present.

A call is *grad-eligible* (routed through the backward machinery) when
``dropout_p > 0`` or grad mode is on and q/k/v require grad; its forward row
key carries the ``"grad "`` prefix and its backward row the ``"bwd "`` prefix
(``base.GRAD_PREFIX`` / ``base.BWD_PREFIX``). One build fact these tests
depend on cannot be assumed from the test process and is read from the job's
environment instead of the build:

  * ``HIPDNN_TORCH_TEST_FLYDSL`` -- ``"on"``/``"off"``: whether the FlyDSL
    engines (``hipkernel:flydsl_*``) are in the build, which needs the
    provider built with FlyDSL enabled; the kernel ingestor alone does not
    provide them. Only FlyDSL serves dropout, so every test here that needs
    a SERVED dropout call skips cleanly unless this is
    ``"on"``; ASM-only builds also serve far fewer shapes, so most other
    cases pin an MHA D=128 shape ASM covers in every build state instead of
    gating on this variable.

Expectations that differ by architecture are derived from the device's
``gcnArchName``, not from the environment.
"""

import contextlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading

import pytest

pytestmark = pytest.mark.gpu

# bf16 carries ~8 bits of mantissa; f16 ~11 (test_parity.py's own tolerances);
# f32 engines accumulate in f32 as well, so a tight bound still separates a
# wrong gradient from rounding.
_TOL = {
    "f16": dict(rtol=2e-2, atol=2e-2),
    "bf16": dict(rtol=4e-2, atol=4e-2),
    "f32": dict(rtol=1e-3, atol=1e-3),
}
# Relative L2 error bound for gradients under a random dO: dQ/dK entries are
# small next to the elementwise _TOL, so _TOL alone would let a wrong dQ/dK
# through, while a wrong gradient is an O(1) relative error.
_REL_TOL = {"f16": 1e-2, "bf16": 3e-2, "f32": 1e-4}
_GRAD_PREFIX = "grad "
_BWD_PREFIX = "bwd "
_SUBPROC = pathlib.Path(__file__).with_name("_sdpa_bwd_subproc.py")


def _tok(torch, dtype):
    return {
        torch.float16: "f16",
        torch.bfloat16: "bf16",
        torch.float32: "f32",
    }[dtype]


def _assert_parity(torch, got, want, dtype):
    tol = _TOL[_tok(torch, dtype)]
    torch.testing.assert_close(got.float(), want.float(), **tol)


def _assert_rel_parity(torch, got, want, dtype):
    got_f, want_f = got.float(), want.float()
    want_norm = want_f.norm().item()
    assert want_norm > 0, "reference gradient is identically zero"
    rel = (got_f - want_f).norm().item() / want_norm
    assert rel < _REL_TOL[_tok(torch, dtype)], f"relative L2 error {rel:.3e}"


def _census_key(prefix, sq, skv, d, dtype_tok):
    return f"{prefix}Sq={sq},Skv={skv},D={d},dtype={dtype_tok}"


def _grad_row(ov, sq, skv, d, dtype_tok):
    return ov.census().get(_census_key(_GRAD_PREFIX, sq, skv, d, dtype_tok))


def _bwd_row(ov, sq, skv, d, dtype_tok):
    return ov.census().get(_census_key(_BWD_PREFIX, sq, skv, d, dtype_tok))


def _reason_matching(ov, prefix):
    matches = [r for r in ov.fallback_reasons() if r.startswith(prefix)]
    assert (
        matches
    ), f"no fallback reason starting {prefix!r}; got {sorted(ov.fallback_reasons())}"
    return matches[0]


def _assert_named_engine(engines):
    assert engines, "no engine recorded on a served row"
    for e in engines:
        assert not e.startswith("0x"), f"engine name is hex, not resolved: {e}"


@contextlib.contextmanager
def _routed_sdpa():
    """Install just the sdpa override, reset its census, yield it, uninstall --
    the backward-test analogue of ``test_parity.py``'s ``_run_routed``."""
    import hipdnn_torch

    ov = hipdnn_torch.overrides()["sdpa"]
    hipdnn_torch.install(["sdpa"])
    ov.reset()
    try:
        yield ov
    finally:
        hipdnn_torch.uninstall(["sdpa"])


def _flydsl_state():
    v = os.environ.get("HIPDNN_TORCH_TEST_FLYDSL")
    return v.lower() if v else None


def _arch_name(torch):
    """The current device's ``gcnArchName`` (for example ``gfx942:sramecc+``)."""
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName


def _whole_call_decline_prefix(torch):
    """The fallback-reason prefix of a D=100 grad call's whole-call decline.

    Measured on gfx950: FlyDSL ON declines at the backward stage
    (``grad: bwd:``), FlyDSL OFF at the forward-with-stats stage
    (``grad: fwd+stats:``). The stage is not measured elsewhere, nor when
    the FlyDSL state is unknown, so those only assert ``grad:``."""
    if not _arch_name(torch).startswith("gfx950"):
        return "grad:"
    return {"on": "grad: bwd:", "off": "grad: fwd+stats:"}.get(_flydsl_state(), "grad:")


def _require_flydsl_on():
    if _flydsl_state() != "on":
        pytest.skip(
            "HIPDNN_TORCH_TEST_FLYDSL not 'on'; dropout is served only by "
            "FlyDSL and this case needs a SERVED dropout call"
        )


def _qkv_bshd(torch, b, sq, skv, hq, hkv, d, dtype, requires_grad=True):
    """A BSHD-view Q/K/V triple (the usual HF layout: a dense [B,S,H,D] buffer
    viewed as [B,H,S,D] via ``transpose(1, 2)``), GQA-capable (Hkv != Hq)."""
    q = torch.randn(b, sq, hq, d, device="cuda", dtype=dtype).transpose(1, 2)
    k = torch.randn(b, skv, hkv, d, device="cuda", dtype=dtype).transpose(1, 2)
    v = torch.randn(b, skv, hkv, d, device="cuda", dtype=dtype).transpose(1, 2)
    if requires_grad:
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
    return q, k, v


def _clone_leaf(t):
    return t.detach().clone().requires_grad_(t.requires_grad)


def _scaled_qkv(torch, b, s, h, d, dtype, requires_grad):
    """A BSHD-view Q/K/V triple whose Q and K are shrunk by 4x, so an explicit
    attention scale of 0.5 or 2.0 keeps the scores O(1). Unshrunk, the softmax
    saturates to a near one-hot and hides a wrong scale."""
    q, k, v = _qkv_bshd(torch, b, s, s, h, h, d, dtype, requires_grad=False)
    q.mul_(0.25)
    k.mul_(0.25)
    if requires_grad:
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
    return q, k, v


_FNV_OFFSET_BASIS = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_PATH_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    }
)
_PATH_ILLEGAL_PUNCT = frozenset(b':/\\*?"<>|')


def _sanitize_for_path(raw):
    """Exact reimplementation of
    ``hipdnn_data_sdk::utilities::sanitizeForPath`` (PathSanitizer.hpp):
    ``<sanitized stem>-<16 lowercase hex FNV-1a64 digest of raw>``. The hash
    is the standard 64-bit FNV-1a (offset 0xcbf29ce484222325, prime
    0x100000001b3) over the untruncated, unsanitized UTF-8 bytes of ``raw``;
    the stem replaces control/non-ASCII/illegal-punctuation bytes with
    ``_``, truncates to 96 bytes, strips leading/trailing dots, and breaks a
    reserved Windows device name (the part before the first dot)."""
    raw_bytes = raw.encode("utf-8")

    # fnv1aHash(data, size) special-cases size==0 to 0 (StringUtil.hpp); the
    # offset basis is only ever the SEED for a non-empty byte loop.
    h = _FNV_OFFSET_BASIS
    for b in raw_bytes:
        h ^= b
        h = (h * _FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    if not raw_bytes:
        h = 0

    stem_bytes = bytearray()
    for b in raw_bytes:
        if len(stem_bytes) >= 96:
            break
        stem_bytes.append(
            ord("_") if (b < 0x20 or b >= 0x7F or b in _PATH_ILLEGAL_PUNCT) else b
        )
    stem = stem_bytes.decode("ascii").strip(".")
    if not stem:
        stem = "_"
    else:
        dot = stem.find(".")
        base_len = len(stem) if dot == -1 else dot
        if stem[:base_len].upper() in _PATH_RESERVED_STEMS:
            stem = stem[:base_len] + "_" + stem[base_len:]
    return f"{stem}-{h:016x}"


def _winner_shard_has_record(path):
    """True past LineStore's bare version line (first line, LineStore.hpp)
    there is at least one non-blank record line. A non-empty shard alone
    does not prove a write: a winner-cache read miss also creates a shard
    stamped with only the version line and no records (Environment.md:408)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return any(line.strip() for line in lines[1:])


def _misaligned_like(t):
    """A tensor with ``t``'s exact shape/stride/dtype/device and VALUES,
    whose ``data_ptr()`` sits one element off a 16-byte boundary (the
    alignment ``execute`` rejects): slice a buffer one element larger by 1
    element (torch's allocator cannot have rounded back onto the boundary
    for every dtype), then copy ``t``'s values in -- an uninitialized view
    would read back as allocator garbage (occasionally NaN/Inf in bf16),
    making the parity check flaky for reasons unrelated to alignment."""
    flat = t.new_empty(t.numel() + 1)
    m = flat[1:].as_strided(t.shape, t.stride())
    m.copy_(t)
    return m


def _philox_mask_fn():
    """``hipdnn_sdpa._philox.philox_mask`` from the sibling
    ``tools/sdpa_conformance`` package (the same oracle that tool's own
    dropout tests use)."""
    conformance_root = pathlib.Path(__file__).resolve().parents[2] / "sdpa_conformance"
    if str(conformance_root) not in sys.path:
        sys.path.insert(0, str(conformance_root))
    try:
        from hipdnn_sdpa._philox import philox_mask
    except ImportError as exc:
        pytest.skip(f"hipdnn_sdpa (sdpa_conformance) not importable: {exc}")
    return philox_mask


def _manual_attention_with_mask(q, k, v, keep, p, *, causal, scale=None):
    """Manual dropout attention from an explicit keep mask -- an oracle
    independent of both hipDNN and native torch. Differentiable: ``q``/``k``/
    ``v`` may be autograd leaves."""
    import torch

    d = q.shape[-1]
    scale = scale if scale is not None else 1.0 / (d**0.5)
    scores = (q.double() @ k.double().transpose(-2, -1)) * scale
    if causal:
        sq, skv = scores.shape[-2], scores.shape[-1]
        tril = torch.ones(sq, skv, dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~tril, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    attn = attn * keep.to(attn.dtype) / (1.0 - p)
    return attn @ v.double()


def _fail_nth_execute(real_execute, n):
    """A patched ``OpOverride._execute`` that raises ``NotApplicable`` on
    exactly the ``n``-th call (1-based) and delegates to the real
    implementation otherwise -- lets the generator-rewind and backward-
    fault-injection tests target one specific graph's
    execute (fwd is always first, backward second) without reaching into
    cache-key internals. ``NotApplicable`` (not a bare exception) matters:
    the backward's native-recompute handler catches only ``except NotApplicable``
    (base.py's own fallback ladder does the same for the forward). The
    returned function's ``calls`` dict counts every call (``calls["i"]``), so a
    test can assert the injected failure was actually reached."""
    calls = {"i": 0}

    def _patched(self, entry, variant_pack, device):
        calls["i"] += 1
        if calls["i"] == n:
            from hipdnn_torch.base import NotApplicable

            raise NotApplicable("execute: injected failure")
        return real_execute(self, entry, variant_pack, device)

    _patched.calls = calls
    return _patched


def _run_subproc(mode, extra_env=None, unset_env=(), timeout=300):
    env = dict(os.environ)
    for key in unset_env:
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, str(_SUBPROC), mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert (
        proc.returncode == 0
    ), f"subprocess {mode!r} exited {proc.returncode}:\n{proc.stderr}"
    return proc


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


# --------------------------------------------------------------------------- #
# Dropout mask: _philox.py oracle, optionally native as a second oracle    #
# --------------------------------------------------------------------------- #
def test_dropout_mask_matches_philox_reference_and_native_oracle(torch):
    """The override must draw -- and use -- the exact Philox stream
    AOTriton's own kernels would. Oracle: hipDNN's O AND
    dQ/dK/dV against a float64 manual-attention reference built from
    ``_philox.philox_mask`` at the seed/offset the call actually drew; if
    that mask equals torch's own ``_fill_mem_eff_dropout_mask_`` probe at the
    same state, native ``F.sdpa`` (reseeded AND re-offset to the same draw)
    is a second, independent oracle."""
    _require_flydsl_on()
    import torch.nn.functional as F

    philox_mask = _philox_mask_fn()
    device = torch.device("cuda")
    b, hq, sq, skv, d, p = 2, 4, 64, 64, 64, 0.2
    dtype = torch.bfloat16
    gen = torch.cuda.default_generators[device.index or 0]
    gen.manual_seed(12345)
    seed = gen.initial_seed()

    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    offset_before = int(gen.get_offset())

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        out.sum().backward()

    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    assert (
        row is not None and row["aot"] > 0 and row.get("dropout") == 1
    ), "dropout call did not route to a served grad row"
    bwd_aot, bwd_native = ov.bwd_totals()
    assert (
        bwd_aot > 0 and bwd_native == 0
    ), f"dropout backward did not run in hipDNN (aot={bwd_aot}, native={bwd_native})"

    keep = philox_mask(b, hq, sq, skv, p, seed, offset_before, device)

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    want64 = _manual_attention_with_mask(q64, k64, v64, keep, p, causal=False)
    want64.sum().backward()
    torch.testing.assert_close(out.double(), want64.detach(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(q.grad.double(), q64.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.grad.double(), k64.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v.grad.double(), v64.grad, rtol=2e-2, atol=2e-2)

    probe = torch.zeros(b, hq, sq, skv, dtype=torch.float32, device=device)
    try:
        torch.ops.aten._fill_mem_eff_dropout_mask_(probe, p, seed, offset_before)
    except (AttributeError, RuntimeError) as exc:
        pytest.skip(f"_fill_mem_eff_dropout_mask_ unavailable: {exc}")
    native_keep = probe >= p

    if torch.equal(keep, native_keep):
        gen.manual_seed(seed)
        gen.set_offset(
            offset_before
        )  # replay the EXACT state the routed call drew from
        q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
        want = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=p)
        _assert_parity(torch, out, want, dtype)


# --------------------------------------------------------------------------- #
# Generator offset delta / RNG routing                                    #
# --------------------------------------------------------------------------- #
def _offset_delta(gen, seed, fn):
    gen.manual_seed(seed)
    before = gen.get_offset()
    out = fn()
    after = gen.get_offset()
    return out, after - before


@pytest.mark.parametrize(
    "name, hq, hkv, d, dtype, causal, mask_kind",
    [
        ("flash_eligible_bf16", 8, 8, 64, "bf16", True, None),
        ("masked_efficient_fp32", 8, 8, 64, "f32", False, "float"),
        ("gqa_bf16", 8, 2, 64, "bf16", False, None),
    ],
)
def test_dropout_generator_offset_delta_matches_native(
    torch, name, hq, hkv, d, dtype, causal, mask_kind
):
    """The generator offset delta a call draws must equal native's delta
    from the identical starting state -- checked as a black box, by running
    native and the override from the same seed and diffing
    ``Generator.get_offset()``, not by re-deriving the backend's advance
    arithmetic (that is a separate CPU unit-test surface). Also asserts
    routing was actually SERVED when FlyDSL is on: the delta-equality check
    alone cannot distinguish "routed and matched native's advance" from "
    declined and ran the same native call twice"."""
    import torch.nn.functional as F

    torch_dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[dtype]
    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, sq, skv, p = 2, 64, 64, 0.1
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hkv, d, torch_dtype)
    kwargs = {"dropout_p": p, "is_causal": causal, "enable_gqa": hkv != hq}
    if mask_kind == "float":
        kwargs["attn_mask"] = torch.zeros(
            b, 1, sq, skv, device="cuda", dtype=torch_dtype
        )

    _, native_delta = _offset_delta(
        gen, 2024, lambda: F.scaled_dot_product_attention(q, k, v, **kwargs)
    )
    with _routed_sdpa() as ov:
        _, routed_delta = _offset_delta(
            gen, 2024, lambda: F.scaled_dot_product_attention(q, k, v, **kwargs)
        )
        if _flydsl_state() == "on":
            aot, native = ov.totals()
            if name == "masked_efficient_fp32":
                # The split bwd engine serves f32 (including an f32 bias);
                # the merged engine declines f32.
                # Decline-then-fallthrough to split is the
                # heuristic framework's standard behavior (RFC 0007), but
                # which engines are actually loaded on this build/arch is
                # not independently confirmed here -- accept a named
                # decline as well as serving, so this does not assert a
                # provider-loading fact this test cannot see.
                assert (
                    aot > 0 or native > 0
                ), f"{name}: call vanished with no count at all (aot=0, native=0)"
            else:
                assert (
                    aot > 0
                ), f"{name}: expected served under FlyDSL ON (native={native})"
    assert (
        routed_delta == native_delta
    ), f"{name}: routed generator delta {routed_delta} != native's {native_delta}"


def test_dropout_offset_delta_matches_native_under_autocast(torch):
    """Fp32 inputs under bf16 autocast: the generator delta must match
    native's even when the autocast cast runs before the dropout gate."""
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d, p = 2, 8, 64, 64, 64, 0.1
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, torch.float32)

    def _call():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=p)

    _, native_delta = _offset_delta(gen, 2024, _call)
    with _routed_sdpa() as ov:
        _, routed_delta = _offset_delta(gen, 2024, _call)
        if _flydsl_state() == "on":
            aot, _ = ov.totals()
            assert aot > 0, "expected served under FlyDSL ON"
    assert routed_delta == native_delta


def test_dropout_ck_preferred_routes_native_with_reason(torch):
    """CK-preferred flash routes native with the CK reason: hipDNN's
    dropout RNG cannot mirror CK's generator advance."""
    try:
        ck = torch.backends.cuda.ROCmFABackend.Ck
        if torch.backends.cuda.preferred_rocm_fa_library() != ck:
            pytest.skip("this wheel's preferred ROCm FA library is not CK")
    except AttributeError:
        pytest.skip("torch.backends.cuda.preferred_rocm_fa_library unavailable")

    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 2, 64, 64, 8, 8, 64, torch.bfloat16)
    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        out.sum().backward()
    aot, native = ov.totals()
    assert aot == 0 and native > 0
    _reason_matching(ov, "dropout: CK flash preferred")


def test_dropout_consecutive_calls_draw_different_masks(torch):
    """Two dropout calls on the same generator never reuse a Philox
    stream offset: each draws a fresh (seed, offset), so their keep masks
    differ."""
    import torch.nn.functional as F

    philox_mask = _philox_mask_fn()
    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    gen.manual_seed(999)
    seed = gen.initial_seed()
    b, hq, sq, skv, d, p = 1, 2, 32, 32, 32, 0.3
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, torch.bfloat16)

    with _routed_sdpa() as ov:
        off1 = int(gen.get_offset())
        F.scaled_dot_product_attention(q, k, v, dropout_p=p).sum().backward()
        off2 = int(gen.get_offset())
        F.scaled_dot_product_attention(q, k, v, dropout_p=p).sum().backward()
        off3 = int(gen.get_offset())
        if _flydsl_state() == "on":
            aot, _ = ov.totals()
            assert aot >= 2, "both dropout calls must route when FlyDSL is on"
            bwd_aot, bwd_native = ov.bwd_totals()
            assert (
                bwd_aot >= 2 and bwd_native == 0
            ), "both dropout backwards must run in hipDNN when FlyDSL is on"

    assert off2 != off1 and off3 != off2
    mask1 = philox_mask(b, hq, sq, skv, p, seed, off1, device)
    mask2 = philox_mask(b, hq, sq, skv, p, seed, off2, device)
    assert not torch.equal(mask1, mask2)


def test_dropout_execute_failure_rewinds_generator_offset(torch, monkeypatch):
    """A forward execute failure after the RNG draw must rewind
    (``gen.set_offset(offset_before)``) before falling back natively: the
    final offset must equal what a direct native
    call draws from the same starting state, never double-advanced -- and
    the injection must actually have fired: the patched ``_execute`` was
    called, the grad row counts exactly one native fallback with the injected
    reason and no served forward, and no backward row exists. Needs FlyDSL:
    without it no engine serves dropout, the call declines at the graph
    probe before any draw, and neither the execute nor the rewind is
    reached."""
    _require_flydsl_on()
    from hipdnn_torch.base import OpOverride

    import hipdnn_torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d = 1, 2, 32, 32, 32
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    ov = hipdnn_torch.overrides()["sdpa"]

    patched = _fail_nth_execute(OpOverride._execute, 1)
    monkeypatch.setattr(type(ov), "_execute", patched)
    hipdnn_torch.install(["sdpa"])
    ov.reset()
    try:
        gen.manual_seed(42)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        out.sum().backward()
        after_routed = gen.get_offset()
    finally:
        hipdnn_torch.uninstall(["sdpa"])

    assert patched.calls["i"] == 1, (
        f"the forward execute must be reached exactly once (got "
        f"{patched.calls['i']} calls); otherwise the rewind is never exercised"
    )
    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    assert row is not None and row["aot"] == 0 and row["native"] == 1, row
    reasons = ov.fallback_reasons()
    assert reasons.get("execute: injected failure") == 1, reasons
    assert ov.bwd_totals() == (0, 0), ov.census()

    gen.manual_seed(42)
    want = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
    want.sum().backward()
    after_native = gen.get_offset()
    assert after_routed == after_native, (
        "a rewound-then-fallback draw must leave the same offset as a plain "
        "native call from the same starting state"
    )


# --------------------------------------------------------------------------- #
# Activation checkpointing                                                #
# --------------------------------------------------------------------------- #
def _checkpoint_run(
    torch, F, q, k, v, *, use_reentrant, with_dropout_module, dropout_p
):
    def _attn(qq, kk, vv):
        o = F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)
        if with_dropout_module:
            o = torch.nn.functional.dropout(o, p=0.1, training=True)
        return o

    out = torch.utils.checkpoint.checkpoint(_attn, q, k, v, use_reentrant=use_reentrant)
    out.sum().backward()
    return out


@pytest.mark.parametrize("use_reentrant", [True, False])
@pytest.mark.parametrize("with_dropout_module", [False, True])
def test_checkpoint_matches_no_checkpoint_run(
    torch, use_reentrant, with_dropout_module
):
    """Reentrant and non-reentrant checkpoint recompute must reach the
    same routing decision on the no_grad first pass and its grad recompute,
    replay the same dropout mask, and leave the generator at the same final
    offset as an uncheckpointed call; census shows 2 hipDNN forwards (one
    ``recompute=1``) and 1 hipDNN backward per call. dropout_p > 0 needs
    FlyDSL (only FlyDSL serves dropout)."""
    _require_flydsl_on()
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d = 2, 4, 64, 64, 64
    dtype_tok = _tok(torch, torch.bfloat16)

    def _make():
        gen.manual_seed(2024)
        return _qkv_bshd(torch, b, sq, skv, hq, hq, d, torch.bfloat16)

    q0, k0, v0 = _make()
    with _routed_sdpa():
        out0 = F.scaled_dot_product_attention(q0, k0, v0, dropout_p=0.1)
        if with_dropout_module:
            out0 = torch.nn.functional.dropout(out0, p=0.1, training=True)
        out0.sum().backward()
    offset0 = gen.get_offset()

    q1, k1, v1 = _make()
    with _routed_sdpa() as ov1:
        out1 = _checkpoint_run(
            torch,
            F,
            q1,
            k1,
            v1,
            use_reentrant=use_reentrant,
            with_dropout_module=with_dropout_module,
            dropout_p=0.1,
        )
        offset1 = gen.get_offset()
        row1 = _grad_row(ov1, sq, skv, d, dtype_tok)
        bwd1 = _bwd_row(ov1, sq, skv, d, dtype_tok)

    _assert_parity(torch, out1, out0, torch.bfloat16)
    for g1, g0 in ((q1.grad, q0.grad), (k1.grad, k0.grad), (v1.grad, v0.grad)):
        _assert_parity(torch, g1, g0, torch.bfloat16)
    assert (
        offset1 == offset0
    ), "checkpoint must leave the generator at the plain-call offset"
    assert row1 is not None and row1["aot"] == 2 and row1.get("recompute") == 1
    assert bwd1 is not None and bwd1["aot"] == 1


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_checkpoint_p0_matches_no_checkpoint_run(torch, use_reentrant):
    """At ``dropout_p == 0`` a checkpointed attention must give the same O and
    gradients as an uncheckpointed routed run, in every build state (no
    dropout, so no FlyDSL requirement), and its grad row must record the
    recompute: the grad recompute inside backward carries ``recompute=1``
    (``torch._C._current_graph_task_id() != -1``), the uncheckpointed
    baseline's row carries none. Both runs serve the backward in hipDNN.

    The grad row's ``aot`` is not pinned to one value: a reentrant
    checkpoint's first pass runs under ``no_grad`` and so takes the plain
    (non-grad) route, leaving only the recompute on the grad row, while a
    non-reentrant checkpoint runs the grad route twice (first forward and
    recompute)."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 4, 64, 64, 128
    dtype = torch.bfloat16
    dtype_tok = _tok(torch, dtype)
    torch.manual_seed(2025)
    q0, k0, v0 = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    q1, k1, v1 = _clone_leaf(q0), _clone_leaf(k0), _clone_leaf(v0)

    with _routed_sdpa() as ov0:
        out0 = F.scaled_dot_product_attention(q0, k0, v0)
        out0.sum().backward()
        row0 = _grad_row(ov0, sq, skv, d, dtype_tok)
        bwd0 = _bwd_row(ov0, sq, skv, d, dtype_tok)

    with _routed_sdpa() as ov1:
        out1 = _checkpoint_run(
            torch,
            F,
            q1,
            k1,
            v1,
            use_reentrant=use_reentrant,
            with_dropout_module=False,
            dropout_p=0.0,
        )
        row1 = _grad_row(ov1, sq, skv, d, dtype_tok)
        bwd1 = _bwd_row(ov1, sq, skv, d, dtype_tok)

    _assert_parity(torch, out1, out0, dtype)
    for g1, g0 in ((q1.grad, q0.grad), (k1.grad, k0.grad), (v1.grad, v0.grad)):
        _assert_parity(torch, g1, g0, dtype)

    assert row0 is not None and row0["aot"] == 1 and row0["native"] == 0, row0
    assert row0.get("recompute") is None, row0
    assert bwd0 is not None and bwd0["aot"] == 1 and bwd0["native"] == 0, bwd0

    assert row1 is not None and row1["aot"] >= 1 and row1["native"] == 0, row1
    assert row1.get("recompute") == 1, row1
    assert bwd1 is not None and bwd1["aot"] >= 1 and bwd1["native"] == 0, bwd1


def test_checkpoint_declined_shape_both_passes_native(torch):
    """A shape the grad probes decline (D=100: not a multiple of 8, and the
    dense row pitch (100) is below the head dim rounded up to 8 (104), so no
    engine serves the grad graph; the call declines with a ``grad:`` reason
    and runs wholly native) must send BOTH the no_grad first pass and its
    grad recompute native under checkpoint --
    the decline-the-whole-call policy applies independently to each pass,
    never a half-routed checkpoint step. On gfx950 the declining stage is
    measured: FlyDSL ON serves the forward with stats on head-padded copies
    and no backward engine serves D=100 (every reason ``grad: bwd:``);
    FlyDSL OFF has no forward-with-stats engine for it (every reason
    ``grad: fwd+stats:``). No backward row is written either way.
    ``dropout_p=0.1`` makes EVERY call grad-eligible regardless of grad
    mode, so both passes take the identical probe-decline path; at p==0 the
    no_grad first pass would instead take the PLAIN (non-grad) key and
    could serve a D=100 non-grad forward (no dQ buffer at all), defeating
    this test's premise."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 2, 32, 32, 4, 4, 100, torch.bfloat16)
    with _routed_sdpa() as ov:
        out = torch.utils.checkpoint.checkpoint(
            lambda qq, kk, vv: F.scaled_dot_product_attention(
                qq, kk, vv, dropout_p=0.1
            ),
            q,
            k,
            v,
            use_reentrant=True,
        )
        out.sum().backward()
    aot, native = ov.totals()
    assert (
        aot == 0 and native == 2
    ), f"expected both passes native, got aot={aot} native={native}"
    assert ov.bwd_totals() == (0, 0), ov.census()
    prefix = _whole_call_decline_prefix(torch)
    reasons = ov.fallback_reasons()
    assert reasons and all(r.startswith(prefix) for r in reasons), reasons


def test_checkpoint_no_grad_first_pass_bit_identical_to_grad_recompute(torch):
    """The no_grad first pass and its grad recompute probe the
    identical graph key and draw the identical (seed, offset), so their O
    must be bit-identical, not merely within tolerance. Needs FlyDSL
    (dropout)."""
    _require_flydsl_on()
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d = 2, 4, 64, 64, 64

    gen.manual_seed(777)
    q, k, v = _qkv_bshd(
        torch, b, sq, skv, hq, hq, d, torch.bfloat16, requires_grad=False
    )
    seed = gen.initial_seed()
    offset = gen.get_offset()

    with _routed_sdpa() as ov:
        with torch.no_grad():
            out_no_grad = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)

        gen.manual_seed(seed)
        gen.set_offset(offset)
        q2 = q.clone().requires_grad_(True)
        k2 = k.clone().requires_grad_(True)
        v2 = v.clone().requires_grad_(True)
        out_grad = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=0.1)
        aot, _ = ov.totals()
        assert (
            aot >= 2
        ), "both passes must route for this bit-identity check to mean anything"

    assert torch.equal(out_no_grad, out_grad)


# --------------------------------------------------------------------------- #
# dO layouts unlike O                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["contiguous_bhsd", "expanded", "misaligned"])
def test_do_layout_variants_match_native(torch, kind):
    """A dense BHSD-contiguous dO (HF's ``transpose(1,2).contiguous()``),
    an expanded (self-overlapping, stride-0) dO, and a 16-byte-misaligned dO
    must all be copied into O's layout first with no execute error and
    grads matching native. MHA D=128 bf16 p=0 is served in every build state
    (with or without FlyDSL), so the backward must run in hipDNN -- otherwise
    the dO copy is never exercised and the parity check compares native with
    native."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 4, 32, 32, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v)  # O follows Q's BSHD view
        if kind == "contiguous_bhsd":
            g = torch.randn(out.shape, device=out.device, dtype=out.dtype)
        elif kind == "expanded":
            g = torch.randn(
                out.shape[0],
                out.shape[1],
                out.shape[2],
                1,
                device=out.device,
                dtype=out.dtype,
            ).expand(out.shape)
        else:
            g = _misaligned_like(out.detach().clone())
            assert g.data_ptr() % 16 != 0
        out.backward(gradient=g)
        bwd_aot, bwd_native = ov.bwd_totals()
        assert bwd_aot == 1 and bwd_native == 0, (
            "this unmasked MHA D=128 shape must be served in every build "
            f"state, or the dO-copy path is never exercised: {ov.census()}"
        )

    want = F.scaled_dot_product_attention(q2, k2, v2)
    want.backward(gradient=g)
    for grad, want_grad in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, grad, want_grad, dtype)


def test_do_size1_axis_stride_difference_is_ignored(torch):
    """A stride mismatch confined to a size-1 axis (B=1 here) must
    NOT trigger a copy or change the result -- only axes with extent > 1
    matter; the declared dO strides are O's own. MHA D=128 bf16 p=0 is served
    in every build state, so the backward must run in hipDNN."""
    import torch.nn.functional as F

    hq, sq, skv, d = 4, 32, 32, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, 1, sq, skv, hq, hq, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v)
        g = out.detach().clone()
        strides = list(g.stride())
        strides[0] += 997  # batch axis has extent 1: any stride there is unread
        g = g.as_strided(g.shape, strides)
        out.backward(gradient=g)
    bwd_aot, bwd_native = ov.bwd_totals()
    assert bwd_aot == 1 and bwd_native == 0, ov.census()

    want = F.scaled_dot_product_attention(q2, k2, v2)
    want.backward(gradient=g)
    for grad, want_grad in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, grad, want_grad, dtype)


# --------------------------------------------------------------------------- #
# GQA                                                                      #
# --------------------------------------------------------------------------- #
def test_gqa_grad_matches_native_and_keeps_hkv(torch):
    """GQA via ``enable_gqa=True``: dK/dV keep Hkv (never expanded to
    Hq); grads vs native autograd. FlyDSL OFF: no engine serves this GQA
    shape (observed: the stats forward itself declines, not specifically
    the backward), so the whole call goes native with a reason starting
    ``grad:``."""
    import torch.nn.functional as F

    b, hq, hkv, sq, skv, d = 2, 8, 2, 64, 64, 64
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hkv, d, torch.bfloat16)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        out.sum().backward()
    assert k.grad.shape == k.shape and v.grad.shape == v.shape

    want = F.scaled_dot_product_attention(q2, k2, v2, enable_gqa=True)
    want.sum().backward()

    if _flydsl_state() == "off":
        aot, native = ov.totals()
        assert aot == 0 and native > 0
        reasons = ov.fallback_reasons()
        assert any(r.startswith("grad:") for r in reasons), reasons
        return

    if _flydsl_state() == "on":
        aot, native = ov.totals()
        assert aot > 0 and native == 0, "GQA must be served when FlyDSL is on"
        bwd_aot, bwd_native = ov.bwd_totals()
        assert (
            bwd_aot > 0 and bwd_native == 0
        ), "GQA backward must run in hipDNN when FlyDSL is on"

    _assert_parity(torch, out, want, torch.bfloat16)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, torch.bfloat16)


# --------------------------------------------------------------------------- #
# Masks                                                                    #
# --------------------------------------------------------------------------- #
def test_bool_mask_and_nongrad_float_mask_route(torch):
    """A bool mask materializes to an additive bias and a non-grad float
    mask passes through as-is; both route the same as unmasked (only a
    float mask that itself requires grad is exempt). FlyDSL OFF: both ASM
    builders reject any bias, so the whole call goes native."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 4, 64, 64, 64
    dtype = torch.bfloat16
    for mask_kind in ("bool", "float_nongrad"):
        q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
        q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
        if mask_kind == "bool":
            mask = torch.ones(b, 1, sq, skv, dtype=torch.bool, device="cuda").tril()
        else:
            mask = torch.zeros(b, 1, sq, skv, dtype=dtype, device="cuda")

        with _routed_sdpa() as ov:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            out.sum().backward()

        if _flydsl_state() == "off":
            aot, native = ov.totals()
            assert aot == 0 and native > 0
            _reason_matching(ov, "grad: fwd+stats:")
            continue

        if _flydsl_state() == "on":
            aot, native = ov.totals()
            assert (
                aot > 0 and native == 0
            ), f"{mask_kind} mask must be served when FlyDSL is on"
            bwd_aot, bwd_native = ov.bwd_totals()
            assert (
                bwd_aot > 0 and bwd_native == 0
            ), f"{mask_kind} mask backward must run in hipDNN when FlyDSL is on"

        want = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=mask)
        want.sum().backward()
        _assert_parity(torch, out, want, dtype)
        for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
            _assert_parity(torch, g, gn, dtype)


def test_mask_requiring_grad_routes_native(torch):
    """A float ``attn_mask`` that itself requires grad under grad
    mode always goes native, whatever q/k/v need (learned dBias is out of
    scope)."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 4, 64, 64, 64
    q, k, v = _qkv_bshd(
        torch, b, sq, skv, hq, hq, d, torch.bfloat16, requires_grad=False
    )
    mask = torch.zeros(
        b, 1, sq, skv, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out.sum().backward()
    aot, native = ov.totals()
    assert aot == 0 and native > 0
    _reason_matching(ov, "grad: attn_mask requires grad")


# --------------------------------------------------------------------------- #
# Declines                                                                 #
# --------------------------------------------------------------------------- #
def test_d100_declines_whole_call_with_grad_reason(torch):
    """D=100 is not a multiple of 8, and the dense row pitch (100) is
    below the head dim rounded up to 8 (104), so no engine serves the grad
    graph. The call declines with a ``grad:`` reason and runs wholly
    native; no backward row is written. On gfx950 the declining stage is
    measured: FlyDSL ON serves the forward with stats on head-padded copies
    and no backward engine serves D=100 (every reason ``grad: bwd:``);
    FlyDSL OFF has no forward-with-stats engine for it (every reason
    ``grad: fwd+stats:``)."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 1, 32, 32, 2, 2, 100, torch.bfloat16)
    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v)
        out.sum().backward()
    aot, native = ov.totals()
    assert aot == 0 and native > 0
    assert ov.bwd_totals() == (0, 0), ov.census()
    prefix = _whole_call_decline_prefix(torch)
    reasons = ov.fallback_reasons()
    assert reasons and all(r.startswith(prefix) for r in reasons), reasons


def test_misaligned_operand_declines_before_rng_draw(torch):
    """A 16-byte-misaligned q/k/v view declines ``operand: pointer
    not 16-byte aligned`` -- and the override draws NOTHING of its own at
    p>0 before falling back (the host-side checks run before the probes and
    before the draw): the overall generator advance equals exactly a plain
    native call's own advance, since the decline falls straight through to
    it."""
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d, p = 1, 2, 32, 32, 64, 0.1
    q = _misaligned_like(
        torch.randn(b, hq, sq, d, device="cuda", dtype=torch.bfloat16)
    ).requires_grad_(True)
    k = torch.randn(
        b, hq, skv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn(
        b, hq, skv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    _, native_delta = _offset_delta(
        gen, 5, lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=p)
    )
    with _routed_sdpa() as ov:
        _, routed_delta = _offset_delta(
            gen, 5, lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        )
    assert routed_delta == native_delta, (
        "the decline must fall straight through to native with no extra "
        "draw of its own"
    )
    aot, native = ov.totals()
    assert aot == 0 and native > 0
    _reason_matching(ov, "operand: pointer not 16-byte aligned")


def test_seq_stride_less_than_d_declines_before_rng_draw(torch):
    """Q/k/v rows must not alias (head-dim stride 1, seq stride >= D); a
    narrower seq stride declines ``operand: stride``, with the same
    no-extra-draw property as the alignment decline above."""
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    b, hq, sq, skv, d, p = 1, 2, 32, 32, 64, 0.1
    base = torch.randn(b, hq, sq, d, device="cuda", dtype=torch.bfloat16)
    q = base.as_strided(
        (b, hq, sq, d), (base.stride(0), base.stride(1), d // 2, 1)
    ).requires_grad_(True)
    k = torch.randn(
        b, hq, skv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn(
        b, hq, skv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    _, native_delta = _offset_delta(
        gen, 5, lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=p)
    )
    with _routed_sdpa() as ov:
        _, routed_delta = _offset_delta(
            gen, 5, lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        )
    assert routed_delta == native_delta
    aot, native = ov.totals()
    assert aot == 0 and native > 0
    _reason_matching(ov, "operand: stride")


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("operand", ["key", "value", "attn_mask"])
def test_operand_off_query_device_routes_native_with_native_error(
    torch, operand, requires_grad
):
    """A CUDA query with one other operand (key, value or a float attn_mask)
    on the CPU declines before any graph is built or any pointer is handed to
    hipDNN, with the reason ``"<operand> not on query device"``, and the whole
    call runs native with the caller's own arguments: native's own error (or
    result) comes back, never a hipDNN execute reading a host pointer as a
    device address. Unmasked MHA D=128 bf16 is a shape served in every build
    state, so for key and value only the device check stands between the call
    and an execute. Both the plain and the grad-eligible routes are covered."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(
        torch, b, sq, skv, hq, hq, d, dtype, requires_grad=requires_grad
    )
    mask = None
    if operand == "key":
        k = k.detach().cpu().requires_grad_(requires_grad)
    elif operand == "value":
        v = v.detach().cpu().requires_grad_(requires_grad)
    else:
        mask = torch.zeros(b, 1, sq, skv, dtype=dtype)  # CPU float mask

    def _call():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    native_exc = None
    try:
        want = _call()
    except Exception as exc:  # noqa: BLE001 -- recorded, compared below
        native_exc = exc

    with _routed_sdpa() as ov:
        if native_exc is not None:
            with pytest.raises(type(native_exc)):
                _call()
        else:
            got = _call()
    torch.cuda.synchronize()  # surfaces an asynchronous memory fault here

    reasons = ov.fallback_reasons()
    assert reasons == {f"{operand} not on query device": 1}, reasons
    assert ov.totals() == (0, 1), ov.census()
    assert ov.bwd_totals() == (0, 0), ov.census()
    if native_exc is None:
        _assert_parity(torch, got, want, dtype)


@pytest.mark.parametrize("key_on_current", [False, True], ids=["cuda1", "key-cuda0"])
def test_operands_on_non_current_gpu(torch, key_on_current):
    """Q/K/V on ``cuda:1`` while the current device is ``cuda:0``: every pointer,
    the workspace and the bound stream must come from the operands' device,
    never the current one. All three on ``cuda:1`` is served in hipDNN
    (forward and backward, MHA D=128 bf16 p=0, every build state) and O and
    dQ/dK/dV match native under a seeded random dO. Moving K to ``cuda:0``
    (the current device, but not the query's) declines with
    ``"key not on query device"`` and the call runs native with its own error
    or result. Needs two visible GPUs; skips otherwise."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    import torch.nn.functional as F

    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    dtype = torch.bfloat16
    other = torch.device("cuda:1")
    torch.manual_seed(20265)
    with torch.cuda.device(0):
        assert torch.cuda.current_device() == 0
        q, k, v = (
            t.to(other).requires_grad_(True)
            for t in _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype, False)
        )
        if key_on_current:
            k = k.detach().to("cuda:0").requires_grad_(True)
        q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

        def _step(qq, kk, vv, do=None):
            out = F.scaled_dot_product_attention(qq, kk, vv)
            out.backward(torch.randn_like(out) if do is None else do)
            return out

        native_exc = None
        if key_on_current:
            try:
                _step(q2, k2, v2)
            except Exception as exc:  # noqa: BLE001 -- recorded, compared below
                native_exc = exc
            with _routed_sdpa() as ov:
                if native_exc is not None:
                    with pytest.raises(type(native_exc)):
                        _step(q, k, v)
                else:
                    _step(q, k, v)
        else:
            do = torch.randn(b, hq, sq, d, device=other, dtype=dtype)
            with _routed_sdpa() as ov:
                out = _step(q, k, v, do)
            want = _step(q2, k2, v2, do)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    if key_on_current:
        reasons = ov.fallback_reasons()
        assert reasons == {"key not on query device": 1}, reasons
        assert ov.totals() == (0, 1), ov.census()
        assert ov.bwd_totals() == (0, 0), ov.census()
        return
    assert ov.totals() == (1, 0), ov.census()
    assert ov.bwd_totals() == (1, 0), ov.census()
    assert out.device == other
    _assert_parity(torch, out, want, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert g.device == other
        _assert_parity(torch, g, gn, dtype)
        _assert_rel_parity(torch, g, gn, dtype)


# --------------------------------------------------------------------------- #
# Backward execute fault injection                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("causal", "scale"),
    [
        pytest.param(False, None, id="default"),
        pytest.param(True, None, id="causal"),
        pytest.param(False, 0.5, id="scale"),
    ],
)
def test_p4_fault_injection_p_zero_recomputes_natively(
    torch, monkeypatch, caplog, causal, scale
):
    """A backward execute failure at p==0 recomputes natively --
    WARNING logged, ``bwd_recompute=1``, ``bwd_totals()`` native += 1, the
    grad row's aot UNCHANGED by the failure, the bwd row's aot stays 0, and
    the recompute must call the saved native function (sdpa.py's ``_native``
    closure), never the patched attribute: the grad row (the only row this
    shape/dtype key can ever address -- a re-entered call updates it, it
    never creates a second one) must carry no ``recompute`` extra. A
    buggy re-entrant call into the wrapped attribute would pick one up
    wrongly: ``recompute`` is set from ``torch._C._current_graph_task_id()
    != -1`` (sdpa.py), true for any call nested inside this test's own
    ``.backward()``, recompute or not. MHA D=128 bf16 p=0, causal or not and
    with an explicit scale of 0.5, is servable in every build state (with or
    without FlyDSL), so the fault injection reaches a real backward
    ``_execute`` call regardless. The recomputed dQ/dK/dV must equal native
    autograd's on cloned inputs with the same ``is_causal`` and ``scale``
    under a seeded random dO; the census alone would pass an all-zero or
    wrong recompute result, and the ``causal`` and ``scale`` cases fail a
    recompute that drops either argument. The ``scale`` case shrinks Q and K
    (``_scaled_qkv``) so the softmax does not saturate and hide a wrong
    scale."""
    import logging

    from hipdnn_torch.base import OpOverride

    import hipdnn_torch
    import torch.nn.functional as F

    torch.manual_seed(20263)
    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    if scale is None:
        q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, torch.bfloat16)
    else:
        q, k, v = _scaled_qkv(torch, b, sq, hq, d, torch.bfloat16, requires_grad=True)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
    ov = hipdnn_torch.overrides()["sdpa"]

    # call 1 == the forward's execute (succeeds); call 2 == the backward's.
    monkeypatch.setattr(type(ov), "_execute", _fail_nth_execute(OpOverride._execute, 2))
    hipdnn_torch.install(["sdpa"])
    ov.reset()
    try:
        with caplog.at_level(logging.WARNING, logger="hipdnn_torch"):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
            do = torch.randn_like(out)
            out.backward(do)
    finally:
        hipdnn_torch.uninstall(["sdpa"])

    dtype_tok = _tok(torch, torch.bfloat16)
    grad_row = ov.census()[_census_key(_GRAD_PREFIX, sq, skv, d, dtype_tok)]
    bwd_row = ov.census()[_census_key(_BWD_PREFIX, sq, skv, d, dtype_tok)]
    assert (
        grad_row["aot"] == 1
    ), "the forward served fine; unaffected by the bwd failure"
    assert grad_row.get("recompute") is None, (
        "grad row picked up a recompute extra -- the native recompute "
        "re-entered the wrapped attribute instead of calling the saved "
        "native function directly"
    )
    assert bwd_row["aot"] == 0 and bwd_row["native"] == 1
    assert bwd_row.get("bwd_recompute") == 1
    _, bwd_native = ov.bwd_totals()
    assert bwd_native == 1
    assert any("recomputed natively" in r.message for r in caplog.records)

    # Run after uninstall, so the reference shares no state with the recompute.
    want = F.scaled_dot_product_attention(q2, k2, v2, is_causal=causal, scale=scale)
    want.backward(do)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, torch.bfloat16)
        _assert_rel_parity(torch, g, gn, torch.bfloat16)


def test_p4_fault_injection_p_nonzero_raises(torch, monkeypatch):
    """At p>0 a backward execute failure RAISES -- a native recompute
    would use a different (non-replayed) dropout mask, so no fallback is
    attempted. Needs FlyDSL (p>0 only ever reaches a real backward execute
    via FlyDSL)."""
    _require_flydsl_on()
    from hipdnn_torch.base import OpOverride

    import hipdnn_torch
    import torch.nn.functional as F

    b, hq, sq, skv, d = 1, 8, 16, 16, 128
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, torch.bfloat16)
    ov = hipdnn_torch.overrides()["sdpa"]

    patched = _fail_nth_execute(OpOverride._execute, 2)
    monkeypatch.setattr(type(ov), "_execute", patched)
    hipdnn_torch.install(["sdpa"])
    ov.reset()
    try:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        with pytest.raises(RuntimeError):
            out.sum().backward()
    finally:
        hipdnn_torch.uninstall(["sdpa"])
    assert patched.calls["i"] == 2, (
        f"the backward execute must be the one that raised (got "
        f"{patched.calls['i']} execute calls)"
    )
    assert ov.bwd_totals() == (0, 0), ov.census()


def test_p4_fault_injection_recompute_ignores_ambient_autocast(torch, monkeypatch):
    """A p==0 backward execute failure recomputes natively with CUDA autocast
    disabled, even when ``.backward()`` runs inside ``torch.autocast`` of
    another dtype: the recompute must run in the saved operands' dtype
    (bf16 here) and return gradients in it. V is scaled to ~1e5, inside bf16's
    range but past fp16's (65504), so a recompute that autocast quietly
    re-casts to fp16 overflows to inf and returns non-finite gradients.
    MHA D=128 bf16 p=0 is served in every build state, so the injected
    failure reaches a real backward ``_execute`` regardless; the recompute is
    observed through a spy on ``sdpa._recompute_native``, so the test cannot
    pass without running it."""
    from hipdnn_torch.base import OpOverride

    import hipdnn_torch
    import hipdnn_torch.sdpa as sdpa_mod
    import torch.nn.functional as F

    torch.manual_seed(20265)
    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype, requires_grad=False)
    v.mul_(1e5)
    for t in (q, k, v):
        t.requires_grad_(True)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
    ov = hipdnn_torch.overrides()["sdpa"]

    real_recompute = sdpa_mod._recompute_native
    recomputed = []

    def _spy(*args, **kwargs):
        grads = real_recompute(*args, **kwargs)
        recomputed.append(tuple(g.dtype for g in grads))
        return grads

    patched = _fail_nth_execute(OpOverride._execute, 2)
    monkeypatch.setattr(type(ov), "_execute", patched)
    monkeypatch.setattr(sdpa_mod, "_recompute_native", _spy)
    hipdnn_torch.install(["sdpa"])
    ov.reset()
    try:
        out = F.scaled_dot_product_attention(q, k, v)
        do = torch.randn_like(out)
        with torch.autocast("cuda", dtype=torch.float16):
            out.backward(do)
    finally:
        hipdnn_torch.uninstall(["sdpa"])

    assert patched.calls["i"] == 2, patched.calls
    assert recomputed == [(dtype, dtype, dtype)], recomputed
    bwd = _bwd_row(ov, sq, skv, d, _tok(torch, dtype))
    assert bwd is not None and bwd["aot"] == 0 and bwd["native"] == 1, bwd
    assert bwd.get("bwd_recompute") == 1, bwd

    want = F.scaled_dot_product_attention(q2, k2, v2)
    with torch.autocast("cuda", dtype=torch.float16):
        want.backward(do)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert g.dtype == dtype, g.dtype
        assert torch.isfinite(g).all(), "recompute overflowed: ran under fp16?"
        _assert_rel_parity(torch, g, gn, dtype)


# --------------------------------------------------------------------------- #
# MHA / GQA parity                                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype_name", ["f16", "bf16"])
@pytest.mark.parametrize("gqa", [False, True])
def test_mha_gqa_p0_grad_matches_native(torch, gqa, dtype_name, causal):
    """P==0 MHA and GQA, causal and non-causal, bf16/fp16: dQ/dK/dV
    match native autograd. With FlyDSL ON this asserts only that SOME
    engine served and is named (ASM may win the unmasked MHA bwd at D=128),
    not a specific one. FlyDSL OFF: GQA goes native with a reason starting
    ``grad:`` (not necessarily at the bwd stage); MHA is served, by some named
    engine (not necessarily ASM). FlyDSL state unset: GQA asserts parity
    alone, since only FlyDSL serves it."""
    import torch.nn.functional as F

    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    b, hq, hkv, sq, skv, d = 2, 8, (2 if gqa else 8), 128, 128, 128
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hkv, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
        out.sum().backward()

    native_out = F.scaled_dot_product_attention(
        q2, k2, v2, is_causal=causal, enable_gqa=gqa
    )
    native_out.sum().backward()

    flydsl = _flydsl_state()
    if flydsl == "off" and gqa:
        aot, native = ov.totals()
        assert aot == 0 and native > 0
        reasons = ov.fallback_reasons()
        assert any(r.startswith("grad:") for r in reasons), reasons
        return

    _assert_parity(torch, out, native_out, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, dtype)

    if gqa and flydsl != "on":
        # Only FlyDSL serves GQA; an unknown build state asserts parity alone.
        return

    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    bwd = _bwd_row(ov, sq, skv, d, _tok(torch, dtype))
    assert row and row["aot"] > 0 and row["native"] == 0, f"fwd not served: {row}"
    assert bwd and bwd["aot"] > 0 and bwd["native"] == 0, f"bwd not served: {bwd}"
    _assert_named_engine(row.get("engines", set()))
    _assert_named_engine(bwd.get("engines", set()))


# --------------------------------------------------------------------------- #
# Random dO                                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype_name", ["f16", "bf16"])
@pytest.mark.parametrize("gqa", [False, True])
def test_random_do_grad_matches_native(torch, gqa, dtype_name, causal):
    """A seeded random dO (``out.backward(dO)``) instead of the uniform dO
    of ``out.sum().backward()``: a uniform dO gives every output row and
    column the same upstream gradient, which discriminates a wrong dQ/dK
    weakly. MHA, GQA, causal and not, bf16/fp16, p=0; dQ/dK/dV against
    native autograd on the same dO,
    by the elementwise tolerance and by relative L2 error. FlyDSL OFF:
    GQA goes native with a ``grad:`` reason (as in
    ``test_mha_gqa_p0_grad_matches_native``); MHA D=128 is served by some
    named engine (not necessarily ASM).
    Otherwise MHA and FlyDSL-ON GQA must serve forward and backward; with the
    FlyDSL state unset GQA asserts parity alone."""
    import torch.nn.functional as F

    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    torch.manual_seed(20260)
    b, hq, hkv, sq, skv, d = 2, 8, (2 if gqa else 8), 128, 128, 128
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hkv, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
        do = torch.randn_like(out)
        out.backward(do)

    native_out = F.scaled_dot_product_attention(
        q2, k2, v2, is_causal=causal, enable_gqa=gqa
    )
    native_out.backward(do)

    if _flydsl_state() == "off" and gqa:
        aot, native = ov.totals()
        assert aot == 0 and native > 0
        reasons = ov.fallback_reasons()
        assert any(r.startswith("grad:") for r in reasons), reasons
        return

    if not gqa or _flydsl_state() == "on":
        aot, native = ov.totals()
        assert aot > 0 and native == 0, "forward must be served"
        bwd_aot, bwd_native = ov.bwd_totals()
        assert bwd_aot > 0 and bwd_native == 0, "backward must run in hipDNN"

    _assert_parity(torch, out, native_out, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert g.shape == gn.shape
        _assert_parity(torch, g, gn, dtype)
        _assert_rel_parity(torch, g, gn, dtype)


# --------------------------------------------------------------------------- #
# Explicit attention scale                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_explicit_scale_grad_matches_native(torch, scale, causal):
    """``scale=`` other than the default ``1/sqrt(D)`` must reach both the
    forward-with-stats and the backward graph: O and dQ/dK/dV against native
    autograd under a seeded random dO, causal and not. MHA D=128 bf16 is
    served in every build state, so the call must be served too -- otherwise
    the comparison would be native against native. The scales stay far below
    the very large values at which the ASM engines are numerically unreliable
    (see the README's known-hazard section)."""
    import torch.nn.functional as F

    dtype = torch.bfloat16
    torch.manual_seed(20262)
    b, hq, sq, d = 2, 8, 128, 128
    q, k, v = _scaled_qkv(torch, b, sq, hq, d, dtype, requires_grad=True)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
        do = torch.randn_like(out)
        out.backward(do)

    native_out = F.scaled_dot_product_attention(
        q2, k2, v2, is_causal=causal, scale=scale
    )
    native_out.backward(do)

    aot, native = ov.totals()
    assert aot > 0 and native == 0, "forward must be served"
    bwd_aot, bwd_native = ov.bwd_totals()
    assert bwd_aot > 0 and bwd_native == 0, "backward must run in hipDNN"

    _assert_parity(torch, out, native_out, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, dtype)
        _assert_rel_parity(torch, g, gn, dtype)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_explicit_scale_no_grad_forward_matches_native(torch, scale, causal):
    """The plain (non grad-eligible) forward takes ``scale=`` through its own
    graph builder; O must match native's under the same explicit scale."""
    import torch.nn.functional as F

    dtype = torch.bfloat16
    torch.manual_seed(20263)
    q, k, v = _scaled_qkv(torch, 2, 128, 8, 128, dtype, requires_grad=False)

    with _routed_sdpa() as ov:
        with torch.no_grad():
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    with torch.no_grad():
        want = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

    aot, native = ov.totals()
    assert aot > 0 and native == 0, "the plain forward must be served"
    _assert_parity(torch, out, want, dtype)


# --------------------------------------------------------------------------- #
# float32                                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("causal", [False, True])
def test_f32_grad_matches_native(torch, causal):
    """float32 q/k/v: gradients keep the operand dtype and match native
    autograd under a seeded random dO. Only the FlyDSL split backward engine
    serves f32 (ASM is bf16/f16 only), so on gfx942/gfx950 FlyDSL ON must serve
    the call in hipDNN and FlyDSL OFF must decline it whole with a ``grad:``
    reason and write no backward row. Any other architecture or an unknown
    FlyDSL state accepts either route; parity holds on both."""
    import torch.nn.functional as F

    dtype = torch.float32
    torch.manual_seed(20261)
    b, hq, sq, skv, d = 2, 8, 64, 64, 128
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        do = torch.randn_like(out)
        out.backward(do)

    native_out = F.scaled_dot_product_attention(q2, k2, v2, is_causal=causal)
    native_out.backward(do)

    _assert_parity(torch, out, native_out, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert g.dtype == dtype and g.shape == gn.shape
        _assert_parity(torch, g, gn, dtype)
        _assert_rel_parity(torch, g, gn, dtype)

    aot, native = ov.totals()
    flydsl = _flydsl_state()
    asm_arch = _arch_name(torch).startswith(("gfx942", "gfx950"))
    if asm_arch and flydsl == "on":
        assert aot > 0 and native == 0, "f32 must be served when FlyDSL is on"
        bwd_aot, bwd_native = ov.bwd_totals()
        assert bwd_aot > 0 and bwd_native == 0, "f32 backward must run in hipDNN"
    elif asm_arch and flydsl == "off":
        assert aot == 0 and native > 0, "no engine serves f32 without FlyDSL"
        assert ov.bwd_totals() == (0, 0), ov.census()
        _reason_matching(ov, "grad:")
    elif native:
        _reason_matching(ov, "grad:")
    else:
        assert aot > 0


# --------------------------------------------------------------------------- #
# Subprocess: autograd worker-thread teardown                             #
# --------------------------------------------------------------------------- #
def test_subprocess_backward_exits_zero_and_bwd_row_served(torch):
    """The autograd worker-thread teardown hazard is checked by exit
    code on GPU: the process must exit 0 AND the backward must have
    actually been served (MHA D=128 p=0, servable in every build state) --
    the teardown hazard needs a real hipDNN backward graph alive on the
    worker thread, not a native fallback."""
    proc = _run_subproc("backward")
    row = json.loads(proc.stdout)["census"].get(
        _census_key(_BWD_PREFIX, 16, 16, 128, "bf16")
    )
    assert row is not None and row["aot"] > 0, row


def test_subprocess_forward_only_graph_held_on_ctx_exits_zero(torch):
    """A forward that builds (and the autograd ctx saves) the bwd graph,
    then the process exits WITHOUT ever running backward: the graph (a
    hipDNN GPU resource) stays referenced only by the ctx at interpreter
    teardown, and that teardown must not hang or crash (exit 0)."""
    proc = _run_subproc("forward_only")
    row = json.loads(proc.stdout)["census"].get(
        _census_key(_GRAD_PREFIX, 16, 16, 128, "bf16")
    )
    assert row is not None and row["aot"] > 0, row


@pytest.mark.parametrize("layout", ["packed", "bshd", "contiguous"])
@pytest.mark.parametrize("pin_memory", [True, False])
def test_subprocess_save_on_cpu_restrides_saved_operands(torch, pin_memory, layout):
    """``torch.autograd.graph.save_on_cpu`` hands backward q/k/v copies whose
    strides depend on the pin mode: a pinned copy is a dense BHSD-contiguous
    buffer, a pageable copy (``tensor.cpu()``) keeps a dense tensor's strides
    and lays a gapped one out densely in its own axis order. Backward must
    never hand the kernel unpacked pointers whose strides differ from the
    layout its graph declares: the process must exit 0 (an out-of-bounds read
    faults and poisons it), the backward must be served, and the gradients
    must match native.

    ``packed`` (q/k/v = ``unbind`` of a packed [B,S,3,H,D] QKV buffer on dim 2,
    viewed as [B,H,S,D]) declares a gapped layout and comes back relaid out
    under both pin modes, so backward runs the backward graph declared at
    contiguous BHSD strides instead of copying back into the gapped layout:
    the row carries ``bwd_restride_contig`` and no ``bwd_restride``. ``bshd``
    (``transpose(1, 2)`` of a dense buffer) declares a dense, gap-free layout,
    so a pinned copy is copied back into it (``bwd_restride``) and a pageable
    copy keeps its strides (no extra). BHSD-``contiguous`` never changes (no
    extra). MHA D=128 bf16 p=0 is served in every build state, so every case
    must be served. Run in a subprocess because a fault poisons the
    process."""
    mode = f"restride_{'pin' if pin_memory else 'nopin'}_{layout}"
    payload = json.loads(_run_subproc(mode).stdout)
    census = payload["census"]
    row = census[_census_key(_GRAD_PREFIX, 32, 32, 128, "bf16")]
    bwd = census[_census_key(_BWD_PREFIX, 32, 32, 128, "bf16")]
    assert row["aot"] == 1 and row["native"] == 0, row
    assert bwd["aot"] == 1 and bwd["native"] == 0, bwd
    if layout == "packed":
        assert bwd.get("bwd_restride_contig") == 1, bwd
        assert "bwd_restride" not in bwd, bwd
    elif layout == "bshd" and pin_memory:
        assert bwd.get("bwd_restride") == 1, bwd
        assert "bwd_restride_contig" not in bwd, bwd
    else:
        assert "bwd_restride" not in bwd and "bwd_restride_contig" not in bwd, bwd
    assert "bwd_contig_declined" not in bwd, bwd
    _assert_restride_payload_parity(torch, payload)


@pytest.mark.parametrize(
    "opts",
    [
        pytest.param((), id="default"),
        pytest.param(("causal",), id="causal"),
        pytest.param(("scale",), id="scale"),
        pytest.param(("causal", "scale"), id="causal+scale"),
    ],
)
def test_subprocess_save_on_cpu_packed_compact_graph_keeps_causal_and_scale(
    torch, opts
):
    """Packed QKV under pinned ``save_on_cpu``, called with ``is_causal=True``,
    an explicit ``scale=0.5`` (Q and K shrunk so the softmax does not
    saturate), both, or neither: backward runs the compact backward graph
    (``bwd_restride_contig``, no ``bwd_restride``, no ``bwd_contig_declined``)
    and that graph must declare the same causal flag and scale as the
    forward's, so dQ/dK/dV match native autograd with the same arguments.

    The call is served wherever the engines accept the gapped packed layout
    with these arguments; a causal gapped layout is not accepted by every
    engine set (gfx950 with FlyDSL OFF sends the causal cases native). A call
    that is not served must have gone native whole, with
    exactly one capability decline (``grad: fwd+stats:`` or ``grad: bwd:``);
    its outputs and grads are still compared with native and the case then
    skips, naming the reason. Any other outcome fails."""
    mode = "_".join(("restride", "pin", "packed") + opts)
    payload = json.loads(_run_subproc(mode).stdout)
    census, reasons = payload["census"], payload["reasons"]
    row = census.get(_census_key(_GRAD_PREFIX, 32, 32, 128, "bf16"))
    bwd = census.get(_census_key(_BWD_PREFIX, 32, 32, 128, "bf16"))
    assert row is not None, (census, reasons)
    if row["aot"] == 1 and row["native"] == 0:
        assert bwd is not None, (census, reasons)
        assert bwd["aot"] == 1 and bwd["native"] == 0, bwd
        assert bwd.get("bwd_restride_contig") == 1, bwd
        assert "bwd_restride" not in bwd, bwd
        assert "bwd_contig_declined" not in bwd, bwd
        _assert_restride_payload_parity(torch, payload)
        return

    assert row["aot"] == 0 and row["native"] == 1, (census, reasons)
    assert bwd is None, (census, reasons)
    assert len(reasons) == 1 and sum(reasons.values()) == 1, (census, reasons)
    (reason,) = reasons
    assert reason.startswith(("grad: fwd+stats:", "grad: bwd:")), (census, reasons)
    _assert_restride_payload_parity(torch, payload)
    pytest.skip(f"call declined by the engines, ran native: {reason}")


def _assert_restride_payload_parity(torch, payload):
    """O and dQ/dK/dV of a ``restride_*`` subprocess payload match native."""
    routed, native = payload["routed"], payload["native"]
    got_o, want_o = torch.tensor(routed["o"]), torch.tensor(native["o"])
    _assert_parity(torch, got_o, want_o, torch.bfloat16)
    for key in ("dq", "dk", "dv"):
        got, want = torch.tensor(routed[key]), torch.tensor(native[key])
        _assert_parity(torch, got, want, torch.bfloat16)
        _assert_rel_parity(torch, got, want, torch.bfloat16)


class _PackHookError(Exception):
    """Raised by a test's saved-tensor pack hook; never raised by torch or
    hipdnn_torch, so catching it proves the hook's own exception escaped."""


@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
def test_pack_hook_exception_propagates_without_rerun_or_rewind(torch, dropout_p):
    """A ``saved_tensors_hooks`` pack hook that raises during the forward's
    save fires AFTER the hipDNN forward executed (and, at p>0, after the RNG
    draw). Its exception must propagate unchanged out of the call: no native
    rerun (the grad row keeps exactly one served forward and no native count,
    no fallback reason, no backward row) and, at p>0, no generator rewind --
    the final offset equals the start offset plus native's own advance for
    the same call. p=0 uses MHA D=128, served in every build state; p>0 needs
    FlyDSL (only FlyDSL serves dropout) and skips otherwise."""
    if dropout_p:
        _require_flydsl_on()
    import torch.nn.functional as F

    device = torch.device("cuda")
    gen = torch.cuda.default_generators[device.index or 0]
    dtype = torch.bfloat16
    if dropout_p:
        b, hq, sq, skv, d = 2, 4, 64, 64, 64
    else:
        b, hq, sq, skv, d = 2, 8, 128, 128, 128
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)

    _, native_delta = _offset_delta(
        gen,
        31,
        lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p),
    )

    def _pack(t):
        raise _PackHookError("pack refused")

    def _unpack(t):
        return t

    with _routed_sdpa() as ov:
        gen.manual_seed(31)
        before = gen.get_offset()
        with pytest.raises(_PackHookError, match="pack refused"):
            with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        after = gen.get_offset()

    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    assert row is not None and row["aot"] == 1 and row["native"] == 0, (
        f"the executed hipDNN forward counts once and no native rerun is "
        f"counted: {row}"
    )
    assert not ov.fallback_reasons(), ov.fallback_reasons()
    assert ov.bwd_totals() == (0, 0), ov.census()
    assert after - before == native_delta, (
        f"generator advanced {after - before}, native advances {native_delta}: "
        "the executed forward's draw must stand, neither rewound nor redrawn"
    )


def _relayout(t):
    """``t``'s values in a fresh column-major buffer (every axis order
    reversed): different strides from ``t`` on every pair of extent>1 axes,
    so a saved-tensor unpack hook returning it hands backward a relaid-out
    copy of every saved tensor, including O and the softmax stats."""
    rev = tuple(reversed(range(t.dim())))
    return t.permute(rev).contiguous().permute(rev)


@pytest.mark.parametrize("kind", ["relayout", "misaligned"])
def test_unpack_hook_relaid_saved_tensors_restrided_including_o_and_stats(torch, kind):
    """A custom ``saved_tensors_hooks`` whose unpack returns a relaid-out
    (column-major) or 16-byte-misaligned copy of EVERY saved tensor -- q, k,
    v, and also the dense O and the softmax stats the backward reads: the
    backward must copy each back to its declared dense strides before launch
    (the q/k/v BSHD views declare a gap-free layout, so the gapped restride
    path runs, not the contiguous graph). Served in hipDNN (MHA D=128 bf16
    p=0, every build state) with the ``bwd_restride`` extra counted once and
    no ``bwd_restride_contig``; dQ/dK/dV match native under a seeded random
    dO."""
    import torch.nn.functional as F

    torch.manual_seed(20264)
    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
    unpacked = []

    def _pack(t):
        return t

    def _unpack(t):
        copy = _relayout(t) if kind == "relayout" else _misaligned_like(t)
        unpacked.append(copy)
        return copy

    with _routed_sdpa() as ov:
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out = F.scaled_dot_product_attention(q, k, v)
        do = torch.randn_like(out)
        out.backward(do)

    assert len(unpacked) >= 5, f"q, k, v, O, stats not all unpacked: {len(unpacked)}"
    if kind == "misaligned":
        assert all(t.data_ptr() % 16 != 0 for t in unpacked)
    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    bwd = _bwd_row(ov, sq, skv, d, _tok(torch, dtype))
    assert row is not None and row["aot"] == 1 and row["native"] == 0, row
    assert bwd is not None and bwd["aot"] == 1 and bwd["native"] == 0, bwd
    assert bwd.get("bwd_restride") == 1, bwd
    assert "bwd_restride_contig" not in bwd, bwd
    assert "bwd_contig_declined" not in bwd, bwd

    want = F.scaled_dot_product_attention(q2, k2, v2)
    want.backward(do)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, dtype)
        _assert_rel_parity(torch, g, gn, dtype)


# --------------------------------------------------------------------------- #
# Streams                                                                  #
# --------------------------------------------------------------------------- #
def test_side_stream_forward_backward_matches_native_and_binds_stream(torch):
    """A side-stream grad step must execute hipDNN work on that
    stream (``handle.get_stream()`` returns the side stream's raw handle)
    and match native. The side stream must wait for the default stream's
    writes to q/k/v before reading them."""
    import torch.nn.functional as F

    import hipdnn_torch

    q, k, v = _qkv_bshd(torch, 2, 128, 128, 8, 8, 128, torch.bfloat16)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    s = torch.cuda.Stream()
    s.wait_stream(
        torch.cuda.current_stream()
    )  # q/k/v were written on the default stream
    with _routed_sdpa() as ov:
        with torch.cuda.stream(s):
            out = F.scaled_dot_product_attention(q, k, v)
            out.sum().backward()
        torch.cuda.current_stream().wait_stream(s)
        st = hipdnn_torch.overrides()["sdpa"].state
        assert st.handle.get_stream() == s.cuda_stream
    # MHA D=128 bf16 p=0 is served in every build state; a native run would
    # leave the stream binding unexercised.
    assert ov.totals() == (1, 0), ov.census()
    assert ov.bwd_totals() == (1, 0), ov.census()

    native_out = F.scaled_dot_product_attention(q2, k2, v2)
    native_out.sum().backward()
    _assert_parity(torch, out, native_out, torch.bfloat16)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        _assert_parity(torch, g, gn, torch.bfloat16)


def test_default_stream_loop_never_calls_set_stream(torch, monkeypatch):
    """A default-stream loop must bind the stream at most once (the
    first call when ``bound_stream`` is still 0) and then never call
    ``set_stream`` again -- repeated calls on the same stream are a no-op.
    nanobind's ``Handle`` has no ``dynamic_attr()``, so an instance-level
    ``setattr`` raises; the spy must patch the class."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 1, 32, 32, 8, 8, 128, torch.bfloat16)
    with _routed_sdpa() as ov:
        st = ov.state
        calls = []
        handle_cls = type(st.handle)
        real_set_stream = handle_cls.set_stream

        def _spy(self, sid):
            calls.append(sid)
            return real_set_stream(self, sid)

        monkeypatch.setattr(handle_cls, "set_stream", _spy)

        for _ in range(5):
            out = F.scaled_dot_product_attention(q, k, v)
            out.sum().backward()
        assert (
            len(calls) <= 1
        ), f"set_stream called more than once on one stream: {calls}"
    # Served in every build state (MHA D=128 bf16 p=0): every forward and
    # backward ran in hipDNN, so the spy saw every launch that could rebind.
    assert ov.totals() == (5, 0), ov.census()
    assert ov.bwd_totals() == (5, 0), ov.census()


def test_two_threads_two_streams_outputs_match_and_counts_exact(torch):
    """``st.lock``: two threads calling into the same installed
    override on two different streams must not corrupt the shared census
    counters (counted under the lock) nor each other's results. The native
    reference is the function captured BEFORE ``install()`` patches the
    module attribute -- ``_routed_sdpa()`` patches process-wide, so any call
    made while it is installed (even a differently-named local) goes
    through the override too."""
    import torch.nn.functional as F

    b, hq, sq, skv, d = 1, 8, 16, 16, 128
    dtype = torch.bfloat16
    iters = 200
    native_sdpa = F.scaled_dot_product_attention  # captured before install patches it

    def _worker(stream, results, errors):
        try:
            with torch.cuda.stream(stream):
                q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
                q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
                for _ in range(iters):
                    F.scaled_dot_product_attention(q, k, v).sum().backward()
                out = F.scaled_dot_product_attention(q, k, v)
                native_out = native_sdpa(q2, k2, v2)
                torch.cuda.synchronize()
                results.append((out.detach().clone(), native_out.detach().clone()))
        except Exception as exc:  # noqa: BLE001 -- surfaced on the main thread
            errors.append(exc)

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with _routed_sdpa() as ov:
        results, errors = [], []
        t1 = threading.Thread(target=_worker, args=(s1, results, errors))
        t2 = threading.Thread(target=_worker, args=(s2, results, errors))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, errors
        for out, native_out in results:
            _assert_parity(torch, out, native_out, dtype)

        row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
        bwd = _bwd_row(ov, sq, skv, d, _tok(torch, dtype))
        # iters backward calls + 1 extra routed forward (`out`) per thread;
        # `native_out` uses the captured real function, so it never counts.
        # MHA D=128 bf16 p=0 is served in every build state, so every count
        # is a hipDNN launch.
        assert row is not None and row["aot"] == 2 * (iters + 1), row
        assert row["native"] == 0, row
        assert bwd is not None and bwd["aot"] == 2 * iters, bwd
        assert bwd["native"] == 0, bwd


# --------------------------------------------------------------------------- #
# Subprocess: force mode                                                  #
# --------------------------------------------------------------------------- #
def test_subprocess_force_asm_serves_mha_no_mask(torch):
    """Force mode + ASM_SDPA_ENGINE on bf16 D=128 p=0 MHA, no mask: both
    the fwd-with-stats graph and the bwd graph are built with ONE builder
    (ASM has both), so the whole call is served and both rows name
    ASM."""
    proc = _run_subproc("force_asm")
    payload = json.loads(proc.stdout)
    census = payload["census"]
    row = census[_census_key(_GRAD_PREFIX, 16, 16, 128, "bf16")]
    bwd = census[_census_key(_BWD_PREFIX, 16, 16, 128, "bf16")]
    assert row["aot"] == 1 and row["native"] == 0
    assert bwd["aot"] == 1 and bwd["native"] == 0
    assert row["engines"] == ["ASM_SDPA_ENGINE"]
    assert bwd["engines"] == ["ASM_SDPA_ENGINE"]


def test_subprocess_force_flydsl_bwd_engine_declines_fwd_stats(torch):
    """Force mode pins ONE engine for every graph of a call; a
    FlyDSL engine that serves only the backward makes the fwd-with-stats
    probe decline for that engine -> native with ``grad: fwd+stats:``."""
    proc = _run_subproc("force_flydsl_bwd")
    payload = json.loads(proc.stdout)
    assert payload["route"] == "native"
    assert payload["reason"].startswith("grad: fwd+stats:"), payload["reason"]


@pytest.mark.parametrize("variant", ["gqa", "mask"])
def test_subprocess_force_asm_gqa_or_mask_declines(torch, variant):
    """ASM rejects GQA (bwd) and any bias (both builders); forcing it
    for either shape declines the whole call native with a ``grad:``
    reason."""
    proc = _run_subproc(f"force_asm_{variant}")
    payload = json.loads(proc.stdout)
    assert payload["route"] == "native"
    assert payload["reason"].startswith("grad:"), payload["reason"]


# --------------------------------------------------------------------------- #
# In-place on the output                                                   #
# --------------------------------------------------------------------------- #
def test_inplace_on_output_no_custom_function_creation_error(torch):
    """The custom autograd Function returns the dense allocation, not a
    view the custom-function machinery would mark ``IN_CUSTOM_FUNCTION`` --
    an in-place op on O must not raise "created inside a custom Function"."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 2, 128, 128, 8, 8, 128, torch.bfloat16)
    with _routed_sdpa():
        out = F.scaled_dot_product_attention(q, k, v)
        out.mul_(2.0)  # must not raise IN_CUSTOM_FUNCTION


def test_inplace_on_output_raises_at_backward_parity_with_native(torch):
    """After an in-place op on O, backward must raise for BOTH native
    (flash/efficient) and the override -- parity of failure, not a training
    success (derivatives.yaml saves ``output``; only MATH tolerates it).
    MHA, D=128, no mask, p=0: servable in every build state."""
    import torch.nn.functional as F

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        pytest.skip("torch.nn.attention.sdpa_kernel unavailable in this wheel")

    q, k, v = _qkv_bshd(torch, 2, 128, 128, 8, 8, 128, torch.bfloat16)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v)
        aot, _ = ov.totals()
        assert (
            aot > 0
        ), "this shape must be served in every build state (exercises the dense-allocation path)"
        out.add_(1.0)
        with pytest.raises(RuntimeError):
            out.sum().backward()

    with sdpa_kernel(backends):
        native_out = F.scaled_dot_product_attention(q2, k2, v2)
        native_out.add_(1.0)
        with pytest.raises(RuntimeError):
            native_out.sum().backward()


def test_backward_after_nonin_place_use_works_output_is_permuted_view(torch):
    """A non-in-place use must not raise, and O must be a permuted view
    of the dense allocation ``Function.forward`` returns, not that
    allocation itself. MHA, D=128, no mask, p=0: servable in every build
    state, so the view check is meaningful regardless of which engine
    wins -- guarded on the call actually having routed (``aot > 0``)."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 2, 128, 128, 8, 8, 128, torch.bfloat16)
    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v)
        (out * 2.0).sum().backward()
        assert q.grad is not None and k.grad is not None and v.grad is not None
        aot, _ = ov.totals()
        bwd_aot, bwd_native = ov.bwd_totals()
    assert (
        bwd_aot > 0 and bwd_native == 0
    ), "backward must run in hipDNN, not recompute natively"

    assert (
        aot > 0
    ), "this shape must be served in every build state; the view check needs a routed call"
    assert out._base is not None, "O must be a view, not the dense allocation itself"
    assert out._base.is_contiguous()


# --------------------------------------------------------------------------- #
# Benchmarking guard                                                       #
# --------------------------------------------------------------------------- #
def test_benchmarking_guard_samples_both_graphs_and_writes_winners(torch, tmp_path):
    """A fresh, empty cache root under ``HIPDNN_FORCE_BENCHMARKING=1``
    must sample BOTH the stats-forward and backward graphs for an
    ingestor-served MHA bf16 D=128 p=0 shape with a non-grad, non-causal
    bias (both ASM builders reject any bias, so only ingestor engines can
    serve it -- a shape ASM can never claim), and leave a winner RECORD
    for EACH engine (a non-empty shard alone does not prove a write: a
    read miss also leaves a version-stamped, otherwise empty shard,
    Environment.md:408); first-execute grads must still match native.
    Runs with ``HIPDNN_DISABLE_CACHE`` unset -- it kills on-disk caching
    outright regardless of ``HIPDNN_CACHE_DIR`` and would make the shard
    assertions fail for an unrelated reason. Reads the backend's own C++
    log from the file named by ``HIPDNN_LOG_FILE`` (the test environment must
    export it; without it, or when the file cannot be opened, the backend logs
    to a stderr console sink: ``lockedCreateOutputSink`` in Logging.cpp), not
    the subprocess's stderr."""
    if _flydsl_state() != "on":
        pytest.skip(
            "HIPDNN_TORCH_TEST_FLYDSL not 'on'; this benchmarking guard needs "
            "a FlyDSL engine to serve both graphs (ASM ignores benchmarking)"
        )
    cache_dir = tmp_path / "hipdnn_cache"
    log_file = tmp_path / "hipdnn.log"
    proc = _run_subproc(
        "benchmark_guard",
        extra_env={
            "HIPDNN_CACHE_DIR": str(cache_dir),
            "HIPDNN_FORCE_BENCHMARKING": "1",
            "HIPDNN_LOG_LEVEL": "info",
            "HIPDNN_LOG_FILE": str(log_file),
        },
        unset_env=["HIPDNN_DISABLE_CACHE"],
    )
    payload = json.loads(proc.stdout)
    census = payload["census"]
    grad_row = census.get(_census_key(_GRAD_PREFIX, 8, 8, 128, "bf16"))
    bwd_row = census.get(_census_key(_BWD_PREFIX, 8, 8, 128, "bf16"))
    assert grad_row and grad_row["aot"] == 2 and grad_row["native"] == 0
    assert bwd_row and bwd_row["aot"] == 2 and bwd_row["native"] == 0
    for engines in (grad_row["engines"], bwd_row["engines"]):
        assert engines and all(
            not e.startswith("0x") and e != "ASM_SDPA_ENGINE" for e in engines
        ), engines

    assert log_file.exists(), f"HIPDNN_LOG_FILE was never written: {log_file}"
    log = log_file.read_text(encoding="utf-8", errors="replace")
    assert log, f"HIPDNN_LOG_FILE is empty: {log_file}"

    # The "will benchmark N candidate(s)" log of GenericPlanBuilder.hpp; a
    # gfx950 run observed N==1 after knob filtering for this exact shape (the
    # catalog held only one applicable kernel), and BenchmarkPlan still times
    # it (1 warmup + 7 runs) and logs
    # "benchmarking selected kernel ... among 1 candidate(s)", so N counts,
    # not N>1.
    non_slotted_re = re.compile(
        r"ingestor: engine '(?P<name>[^']+)' will benchmark (?P<n>\d+) candidate\(s\)"
    )
    slotted_re = re.compile(
        r"ingestor: engine '(?P<name>[^']+)' will benchmark its slot program: "
        r"(?P<k>\d+) kernel\(s\) in uncovered slot\(s\)(?P<suffix>.*)"
    )
    selected_line_present = "ingestor: benchmarking selected kernel" in log

    engines = set(grad_row["engines"]) | set(bwd_row["engines"])
    for engine_name in engines:
        non_slotted = [
            m
            for m in non_slotted_re.finditer(log)
            if m.group("name") == engine_name and int(m.group("n")) >= 1
        ]
        slotted = [
            m
            for m in slotted_re.finditer(log)
            if m.group("name") == engine_name and int(m.group("k")) >= 1
        ]
        if non_slotted:
            assert selected_line_present, (
                f"{engine_name}: build-time sampling line seen but no "
                "first-execute selection line in the log"
            )
        elif slotted:
            for m in slotted:
                assert (
                    "a knob filter, workspace limit or shortlist limit is active"
                    not in m.group("suffix")
                ), f"{engine_name}: slotted line's filter-suffix means sampling never ran"
        else:
            pytest.fail(f"no per-engine sampling observable found for {engine_name!r}")

    shards_by_engine = {}
    for p in cache_dir.glob("ingestor-winners/*/*/*/*/*/winners.jsonl"):
        rel = p.relative_to(cache_dir / "ingestor-winners")
        engine_seg = rel.parts[1]  # .../<version>/sanitizeForPath(engine.name)/...
        shards_by_engine.setdefault(engine_seg, []).append(p)

    assert shards_by_engine, f"no winner shard written under {cache_dir}"
    for engine_name in engines:
        key = _sanitize_for_path(engine_name)
        matches = shards_by_engine.get(key, [])
        assert matches and any(_winner_shard_has_record(p) for p in matches), (
            f"no winner record for engine {engine_name!r} (expected "
            f"directory segment {key!r}, sanitizeForPath's exact scheme: "
            f"PathSanitizer.hpp) under {cache_dir}; a non-empty shard alone "
            "does not prove a write -- a read miss also leaves a "
            "version-stamped, otherwise empty shard (Environment.md:408); "
            f"found: {sorted(shards_by_engine)}"
        )

    for step in ("step1", "step2"):
        routed, native = payload[step]["routed"], payload[step]["native"]
        got = torch.tensor(routed["o"])
        want = torch.tensor(native["o"])
        torch.testing.assert_close(got, want, **_TOL["bf16"])
        for key in ("dq", "dk", "dv"):
            torch.testing.assert_close(
                torch.tensor(routed[key]), torch.tensor(native[key]), **_TOL["bf16"]
            )


# --------------------------------------------------------------------------- #
# Mixed engine pair                                                        #
# --------------------------------------------------------------------------- #
def test_subprocess_mixed_engine_pair_asm_fwd_flydsl_bwd(torch):
    """The census does not constrain engine pairs. Force mode cannot
    build this (it pins one engine for every graph); instead a
    ``HIPDNN_HEUR_CONFIG_PATH`` rule prefers ASM_SDPA_ENGINE for the FORWARD
    node only, on a GQA D=128 bf16 p=0 shape where ASM's forward builder
    accepts GQA but its backward builder rejects it
    (its "GQA/MQA backward requires dK/dV head expansion" rejection in
    SdpaBwdPlanBuilder.cpp) -- so the bwd graph must fall through
    to some other (FlyDSL) engine. Asserts the grad row names ASM and the
    bwd row names a DIFFERENT engine, unconditionally (not "if the default
    ranking happened to pick ASM"), and that grads match native (evidence
    for a cross-engine pair). FlyDSL OFF has no GQA backward at all (ASM is
    the only bwd engine and it rejects GQA), so the bwd graph would have
    nothing to fall through to."""
    _require_flydsl_on()
    proc = _run_subproc("mixed_pair")
    payload = json.loads(proc.stdout)
    census = payload["census"]
    row = census[_census_key(_GRAD_PREFIX, 16, 16, 128, "bf16")]
    bwd = census[_census_key(_BWD_PREFIX, 16, 16, 128, "bf16")]
    assert row["aot"] > 0 and row["native"] == 0
    assert bwd["aot"] > 0 and bwd["native"] == 0
    assert row["engines"] == ["ASM_SDPA_ENGINE"], (
        f"the HIPDNN_HEUR_CONFIG_PATH rule must put ASM first for the forward "
        f"node, got {row['engines']}"
    )
    assert bwd["engines"] != ["ASM_SDPA_ENGINE"], (
        "ASM's bwd builder rejects GQA; the bwd engine must differ from the "
        f"fwd engine, got {bwd['engines']}"
    )

    routed, native = payload["routed"], payload["native"]
    got_o = torch.tensor(routed["o"])
    want_o = torch.tensor(native["o"])
    torch.testing.assert_close(got_o, want_o, **_TOL["bf16"])
    for key in ("dq", "dk", "dv"):
        torch.testing.assert_close(
            torch.tensor(routed[key]), torch.tensor(native[key]), **_TOL["bf16"]
        )


# --------------------------------------------------------------------------- #
# Capture and determinism                                                  #
# --------------------------------------------------------------------------- #
def test_dropout_under_cuda_graph_capture_routes_native(torch):
    """A p>0 call under CUDA-graph capture routes native with
    ``dropout: stream capturing`` -- unconditional: capture is declined
    before anything checks whether an engine could otherwise serve it."""
    import torch.nn.functional as F

    q, k, v = _qkv_bshd(torch, 1, 32, 32, 2, 2, 32, torch.bfloat16, requires_grad=False)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with _routed_sdpa() as ov:
        with torch.cuda.graph(graph):
            F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        graph.replay()
        torch.cuda.synchronize()
    aot, native = ov.totals()
    assert native > 0
    _reason_matching(ov, "dropout: stream capturing")


def test_deterministic_mode_routes_native(torch):
    """``torch.use_deterministic_algorithms(True)`` (not warn-only) on
    the grad path routes native with ``grad: deterministic algorithms`` --
    unconditional, declined before any engine probe."""
    import torch.nn.functional as F

    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        q, k, v = _qkv_bshd(torch, 2, 64, 64, 4, 4, 64, torch.bfloat16)
        with _routed_sdpa() as ov:
            out = F.scaled_dot_product_attention(q, k, v)
            out.sum().backward()
        aot, native = ov.totals()
        assert aot == 0 and native > 0
        _reason_matching(ov, "grad: deterministic algorithms")
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
def test_sdpa_kernel_math_only_routes_native_and_double_backward_works(
    torch, dropout_p
):
    """Under ``sdpa_kernel(SDPBackend.MATH)`` (flash, memory-efficient and
    cuDNN all disabled) a grad-eligible call routes native with the reason
    ``"sdpa_kernel forces MATH"`` on its grad row, at any ``dropout_p``, so
    whatever MATH alone supports keeps working: at p=0 a ``create_graph=True``
    double backward runs and matches native MATH on cloned inputs. MHA D=128
    bf16 is served in every build state outside the context, so only the
    backend restriction sends it native; no backward row is written."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        pytest.skip("torch.nn.attention.sdpa_kernel unavailable in this wheel")
    import torch.nn.functional as F

    torch.manual_seed(20266)
    b, hq, sq, skv, d = 2, 8, 128, 128, 128
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hq, d, dtype)
    q2, k2, v2 = _clone_leaf(q), _clone_leaf(k), _clone_leaf(v)

    def _double_backward(qq, kk, vv, do, weights):
        out = F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)
        if dropout_p:
            out.backward(do)
            return out
        grads = torch.autograd.grad(out, (qq, kk, vv), do, create_graph=True)
        sum((g.float() * w).sum() for g, w in zip(grads, weights)).backward()
        return out

    do = torch.randn(b, hq, sq, d, device="cuda", dtype=dtype)
    weights = [torch.randn_like(t, dtype=torch.float32) for t in (q, k, v)]
    with _routed_sdpa() as ov:
        with sdpa_kernel(SDPBackend.MATH):
            out = _double_backward(q, k, v, do, weights)

    row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
    assert row is not None and row["aot"] == 0 and row["native"] == 1, row
    reasons = ov.fallback_reasons()
    assert reasons == {"sdpa_kernel forces MATH": 1}, reasons
    assert ov.bwd_totals() == (0, 0), ov.census()
    if dropout_p:
        return

    with sdpa_kernel(SDPBackend.MATH):
        want = _double_backward(q2, k2, v2, do, weights)
    _assert_parity(torch, out, want, dtype)
    for g, gn in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert g is not None, "double backward produced no gradient"
        _assert_parity(torch, g, gn, dtype)


# --------------------------------------------------------------------------- #
# FlyDSL OFF expected census table, per architecture                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, hq, hkv, d, mask_kind, expect",
    [
        ("mha_d128_nomask", 8, 8, 128, None, "served"),
        ("gqa_d128_nomask", 8, 2, 128, None, "native_gqa"),
        ("mha_d128_bool_mask", 8, 8, 128, "bool", "native_fwd_stats"),
        ("mha_d64_nomask", 8, 8, 64, None, "d64_by_arch"),
    ],
)
def test_flydsl_off_expected_census_per_shape(
    torch, name, hq, hkv, d, mask_kind, expect
):
    """FlyDSL OFF, gfx942 and gfx950 (ASM serves only these two; any other
    architecture skips): ASM serves only MHA, no attn_mask, p=0, with the
    head-dim range of the architecture (``bwd_dispatch::isSupportedArch``,
    ``bwd_dispatch::isBatchShapeSupported`` and ``K_VERIFIED_KERNELS`` in
    SdpaBwdPlanBuilder.cpp). D=128 is served on both. D=64 is served on gfx942
    (64 <= D <= 192) and declined at the backward stage on gfx950
    (64 < D <= 128, or 192/128): ``grad: bwd:``. GQA goes native with a
    reason starting ``grad:`` (not necessarily at the bwd stage). Any mask goes
    native with ``grad: fwd+stats:`` on gfx950, where that stage is measured;
    gfx942 asserts only the ``grad:`` prefix."""
    if _flydsl_state() != "off":
        pytest.skip(
            "HIPDNN_TORCH_TEST_FLYDSL not 'off'; this test states a "
            "FlyDSL-OFF "
            "build's expected census"
        )
    arch = _arch_name(torch)
    gfx950 = arch.startswith("gfx950")
    if not (gfx950 or arch.startswith("gfx942")):
        pytest.skip(f"no FlyDSL-OFF expectation for {arch!r}: ASM serves gfx942/950")
    if expect == "d64_by_arch":
        expect = "native_bwd" if gfx950 else "served"

    import torch.nn.functional as F

    b, sq, skv = 2, 64, 64
    dtype = torch.bfloat16
    q, k, v = _qkv_bshd(torch, b, sq, skv, hq, hkv, d, dtype)
    kwargs = {"enable_gqa": hkv != hq}
    if mask_kind == "bool":
        kwargs["attn_mask"] = torch.ones(b, 1, sq, skv, dtype=torch.bool, device="cuda")

    with _routed_sdpa() as ov:
        out = F.scaled_dot_product_attention(q, k, v, **kwargs)
        out.sum().backward()
    aot, native = ov.totals()

    if expect == "served":
        assert aot > 0 and native == 0
        bwd_aot, bwd_native = ov.bwd_totals()
        assert bwd_aot > 0 and bwd_native == 0
        row = _grad_row(ov, sq, skv, d, _tok(torch, dtype))
        _assert_named_engine(row["engines"])
    elif expect == "native_bwd":
        assert aot == 0 and native > 0
        _reason_matching(ov, "grad: bwd:")
    elif expect == "native_gqa":
        assert aot == 0 and native > 0
        reasons = ov.fallback_reasons()
        assert any(r.startswith("grad:") for r in reasons), reasons
    elif expect == "native_fwd_stats":
        assert aot == 0 and native > 0
        _reason_matching(ov, "grad: fwd+stats:" if gfx950 else "grad:")
