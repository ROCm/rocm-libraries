# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Subprocess bodies for the GPU SDPA-backward scenarios that need a fresh process:

  * autograd worker-thread teardown: the hazard is only observable by
    actually letting the interpreter tear down -- a foreground ``pytest``
    process never exercises that.
  * force mode: ``HIPDNN_TORCH_SELECT=force`` must be set before the first
    ``bootstrap()`` call (``bootstrap.py`` reads it once and caches the
    result), so each force-mode scenario needs its own process.
  * benchmarking guard: needs ``HIPDNN_FORCE_BENCHMARKING`` and
    ``HIPDNN_CACHE_DIR`` set before bootstrap too, and a process-exclusive
    cache root.
  * mixed engine pair: the ``HIPDNN_HEUR_CONFIG_PATH`` rule is a
    process-global preference; isolating it in its own process keeps it from
    leaking into any other test's engine selection.
  * saved-tensor restride: a ``torch.autograd.graph.save_on_cpu`` hook hands
    backward q/k/v copies laid out differently from the forward's; the hazard
    is a device fault that poisons the process, so each case needs its own.

Not a test module itself (the leading underscore keeps pytest from collecting
it); ``tests/test_sdpa_bwd_parity.py`` launches it with ``sys.executable`` and
reads its stdout (one JSON object) and exit code. Never detached/backgrounded:
every mode here runs to completion and exits.

MHA shapes here use D=128 (``64 < D <= 128``, no mask, no GQA), the one
head-dim range ASM serves on every build state (with or without FlyDSL) -- so
the backward graph always reaches a real ``_execute`` call regardless of which
build runs this script.
"""

import json
import os
import sys


def _census_json(ov):
    """``ov.census()`` with its ``engines`` sets made JSON-serializable."""
    rows = {}
    for key, row in ov.census().items():
        row = dict(row)
        if "engines" in row:
            row["engines"] = sorted(row["engines"])
        rows[key] = row
    return rows


def _pack(o, dq, dk, dv):
    """The output and the three gradients as nested lists, JSON-ready."""
    return {
        "o": o.detach().float().cpu().tolist(),
        "dq": dq.float().cpu().tolist(),
        "dk": dk.float().cpu().tolist(),
        "dv": dv.float().cpu().tolist(),
    }


def _qkv(torch, b, s, hq, d, dtype, hkv=None, requires_grad=True):
    hkv = hkv or hq
    q = torch.randn(b, s, hq, d, device="cuda", dtype=dtype).transpose(1, 2)
    k = torch.randn(b, s, hkv, d, device="cuda", dtype=dtype).transpose(1, 2)
    v = torch.randn(b, s, hkv, d, device="cuda", dtype=dtype).transpose(1, 2)
    if requires_grad:
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
    return q, k, v


def _route_outcome(ov, sq, skv, d, dtype_tok):
    """``("served", "")`` or ``("native", <first fallback reason>)`` for a
    single-call grad-eligible scenario."""
    row = ov.census().get(f"grad Sq={sq},Skv={skv},D={d},dtype={dtype_tok}")
    if row and row["native"] and not row["aot"]:
        reasons = ov.fallback_reasons()
        reason = next(iter(reasons), "")
        return "native", reason
    return "served", ""


# --------------------------------------------------------------------------- #
# Autograd worker-thread teardown                                             #
# --------------------------------------------------------------------------- #
def _run_backward():
    import torch
    import torch.nn.functional as F

    import hipdnn_torch

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    q, k, v = _qkv(torch, 1, 16, 8, 128, torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.sum().backward()
    print(json.dumps({"census": _census_json(ov)}))


_HELD = []  # keeps a forward-only output (and the autograd ctx it holds) alive


def _run_forward_only():
    import torch
    import torch.nn.functional as F

    import hipdnn_torch

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    q, k, v = _qkv(torch, 1, 16, 8, 128, torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    _HELD.append(out)  # never call .backward(); the process exits with this held
    print(json.dumps({"census": _census_json(ov)}))


# --------------------------------------------------------------------------- #
# Force mode                                                                  #
# --------------------------------------------------------------------------- #
def _run_force(engine, shape):
    os.environ["HIPDNN_TORCH_SELECT"] = "force"
    os.environ["HIPDNN_TORCH_ENGINE"] = engine

    import torch
    import torch.nn.functional as F

    import hipdnn_torch

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    sq = skv = 16
    d = 128
    if shape == "mha":
        q, k, v = _qkv(torch, 1, sq, 2, d, torch.bfloat16)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    elif shape == "gqa":
        q, k, v = _qkv(torch, 1, sq, 8, d, torch.bfloat16, hkv=2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
    elif shape == "mask":
        q, k, v = _qkv(torch, 1, sq, 2, d, torch.bfloat16)
        mask = torch.zeros(1, 1, sq, skv, device="cuda", dtype=torch.bfloat16)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        raise ValueError(shape)
    out.sum().backward()
    route, reason = _route_outcome(ov, sq, skv, d, "bf16")
    print(json.dumps({"census": _census_json(ov), "route": route, "reason": reason}))


# --------------------------------------------------------------------------- #
# Benchmarking guard                                                          #
# --------------------------------------------------------------------------- #
def _run_benchmark_guard():
    import torch
    import torch.nn.functional as F

    import hipdnn_torch

    b, hq, sq, skv, d = 1, 2, 8, 8, 128
    torch.manual_seed(0)
    mask = torch.zeros(b, 1, sq, skv, device="cuda", dtype=torch.bfloat16)
    native_sdpa = F.scaled_dot_product_attention  # captured before install patches it

    def _native_grads(qq, kk, vv):
        qq = qq.detach().clone().requires_grad_(True)
        kk = kk.detach().clone().requires_grad_(True)
        vv = vv.detach().clone().requires_grad_(True)
        out = native_sdpa(qq, kk, vv, attn_mask=mask, is_causal=False)
        out.sum().backward()
        return out, qq.grad, kk.grad, vv.grad

    q1, k1, v1 = _qkv(torch, b, sq, hq, d, torch.bfloat16)
    native1 = _pack(*_native_grads(q1, k1, v1))

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    out1 = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=mask, is_causal=False)
    out1.sum().backward()
    routed1 = _pack(out1, q1.grad, k1.grad, v1.grad)

    q2, k2, v2 = _qkv(torch, b, sq, hq, d, torch.bfloat16)
    native2 = _pack(*_native_grads(q2, k2, v2))
    out2 = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=mask, is_causal=False)
    out2.sum().backward()
    routed2 = _pack(out2, q2.grad, k2.grad, v2.grad)

    print(
        json.dumps(
            {
                "census": _census_json(ov),
                "step1": {"routed": routed1, "native": native1},
                "step2": {"routed": routed2, "native": native2},
            }
        )
    )


# --------------------------------------------------------------------------- #
# Mixed engine pair                                                           #
# --------------------------------------------------------------------------- #
def _run_mixed_pair():
    """Force mode pins one engine for every graph of a call, so it
    cannot build a mixed pair. Instead, a ``HIPDNN_HEUR_CONFIG_PATH`` rule
    (``SelectionHeuristic::Config``, docs/Environment.md#HIPDNN_HEUR_CONFIG_PATH)
    that matches ``sdpa_fwd`` nodes moves ``ASM_SDPA_ENGINE`` to the front
    of the FORWARD graph's ranking only; the rule never names ``sdpa_bwd``,
    so the backward graph still ranks normally and, for a GQA shape, ASM's
    bwd builder declines it (the "GQA/MQA backward requires dK/dV head
    expansion" rejection in SdpaBwdPlanBuilder.cpp), leaving some other
    (FlyDSL) engine to serve. ``OperationRule::matches`` (EngineOverrideConfig.hpp)
    requires ``tensors.size() == inputs.size()``, and a plain SDPA forward's
    input set is exactly Q, K, V (the ``SdpaAttributes`` branch of
    ConfigBuiltIn.cpp's match-key builder keys them in that order);
    ``"version": 2`` switches the parser
    to named ``tensor_id`` matching (order-independent, any dims via the
    ``-1`` wildcard) instead of positional, with ids
    ``q_tensor_uid``/``k_tensor_uid``/``v_tensor_uid``
    (AutotuneConfigNames.hpp) -- confirmed against
    backend/tests/heuristics/TestConfigBuiltIn.cpp's own
    ``FinalizeMatchesRuleNamingEveryCuSeqLenTensorOfTheNode`` fixture."""
    import tempfile

    import torch
    import torch.nn.functional as F

    rule_path = os.path.join(tempfile.mkdtemp(), "heur_override.json")
    wildcard = [-1, -1, -1, -1]
    with open(rule_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "version": 2,
                "engine_overrides": [
                    {
                        "op": "sdpa_fwd",
                        "engine_name": "ASM_SDPA_ENGINE",
                        "tensors": [
                            {"tensor_id": "q_tensor_uid", "dim": wildcard},
                            {"tensor_id": "k_tensor_uid", "dim": wildcard},
                            {"tensor_id": "v_tensor_uid", "dim": wildcard},
                        ],
                    }
                ],
            },
            fh,
        )
    os.environ["HIPDNN_HEUR_CONFIG_PATH"] = rule_path

    b, hq, hkv, sq, skv, d = 1, 8, 2, 16, 16, 128
    q, k, v = _qkv(torch, b, sq, hq, d, torch.bfloat16, hkv=hkv)
    native_sdpa = F.scaled_dot_product_attention  # captured before install patches it
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    native_out = native_sdpa(q2, k2, v2, enable_gqa=True)
    native_out.sum().backward()

    import hipdnn_torch

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    out.sum().backward()

    print(
        json.dumps(
            {
                "census": _census_json(ov),
                "routed": _pack(out, q.grad, k.grad, v.grad),
                "native": _pack(native_out, q2.grad, k2.grad, v2.grad),
            }
        )
    )


# --------------------------------------------------------------------------- #
# Saved-tensor restride                                                       #
# --------------------------------------------------------------------------- #
def _run_restride(pin_memory, layout, causal=False, scale=None):
    """Backward over q/k/v saved through ``save_on_cpu``. What the hook hands
    backward depends on the pin mode: a pinned copy is a fresh dense
    ``torch.empty(size)`` (always BHSD-contiguous), a pageable copy is
    ``tensor.cpu()``, which keeps the strides of a dense tensor but lays a
    gapped one out densely in its own axis order. Backward must copy any
    operand whose strides differ from the forward's graph back into the
    declared layout before launching, or the kernel reads out of bounds.
    ``layout`` picks the operands:

    * ``packed``: q/k/v are slices of one packed [B,S,3,H,D] QKV buffer,
      viewed as [B,H,S,D]; the gapped strides change under both pin modes.
    * ``bshd``: ``transpose(1, 2)`` of a dense [B,S,H,D] buffer; the strides
      change only for the pinned copy (a pageable copy preserves them).
    * ``contiguous``: BHSD-contiguous; the strides never change.

    ``causal`` and ``scale`` are passed to both the routed and the native call;
    with an explicit ``scale`` Q and K are shrunk by 4x so the softmax does not
    saturate and hide a wrong scale. Routed grads are compared with native
    autograd on clones."""
    import torch
    import torch.nn.functional as F

    import hipdnn_torch

    b, s, h, d = 2, 32, 4, 128
    torch.manual_seed(0)
    native_sdpa = F.scaled_dot_product_attention  # captured before install patches it
    if layout == "bshd":
        q, k, v = _qkv(torch, b, s, h, d, torch.bfloat16)
    elif layout == "packed":
        qkv = torch.randn(b, s, 3, h, d, device="cuda", dtype=torch.bfloat16)
        if scale is not None:
            qkv[:, :, :2].mul_(0.25)
        q, k, v = (qkv[:, :, i].transpose(1, 2).requires_grad_(True) for i in range(3))
    else:
        q, k, v = (
            torch.randn(
                b, h, s, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            for _ in range(3)
        )
    do = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)

    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    native_out = native_sdpa(q2, k2, v2, is_causal=causal, scale=scale)
    native_out.backward(do)

    hipdnn_torch.install(["sdpa"])
    ov = hipdnn_torch.overrides()["sdpa"]
    with torch.autograd.graph.save_on_cpu(pin_memory=pin_memory):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    out.backward(do)

    print(
        json.dumps(
            {
                "census": _census_json(ov),
                "reasons": ov.fallback_reasons(),
                "routed": _pack(out, q.grad, k.grad, v.grad),
                "native": _pack(native_out, q2.grad, k2.grad, v2.grad),
            }
        )
    )


def main(argv):
    mode = argv[1]
    if mode == "backward":
        _run_backward()
    elif mode == "forward_only":
        _run_forward_only()
    elif mode == "force_asm":
        _run_force("ASM_SDPA_ENGINE", "mha")
    elif mode == "force_flydsl_bwd":
        # A FlyDSL engine that serves only the backward: forcing it for a call
        # that also needs a fwd-with-stats graph makes THAT probe decline
        # ("any other pin declines grad-eligible calls"). A real FlyDSL
        # backward-only engine name (no corresponding forward builder).
        _run_force("hipkernel:flydsl_sdpa_bwd_split", "mha")
    elif mode == "force_asm_gqa":
        _run_force("ASM_SDPA_ENGINE", "gqa")
    elif mode == "force_asm_mask":
        _run_force("ASM_SDPA_ENGINE", "mask")
    elif mode == "benchmark_guard":
        _run_benchmark_guard()
    elif mode == "mixed_pair":
        _run_mixed_pair()
    elif mode.startswith("restride_"):
        # restride_<pin|nopin>_<layout>[_causal][_scale]
        _, pin, layout, *opts = mode.split("_")
        if (
            pin not in ("pin", "nopin")
            or layout not in ("packed", "bshd", "contiguous")
            or not set(opts) <= {"causal", "scale"}
            or len(set(opts)) != len(opts)
        ):
            raise SystemExit(f"unknown mode {mode!r}")
        _run_restride(
            pin == "pin",
            layout,
            causal="causal" in opts,
            scale=0.5 if "scale" in opts else None,
        )
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
