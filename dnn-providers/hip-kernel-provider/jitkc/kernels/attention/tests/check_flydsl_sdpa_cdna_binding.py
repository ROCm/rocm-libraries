#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""flydsl_sdpa_cdna's operation binding against the hip kernel provider's packing. CPU only (no GPU).

For real-model attention shapes, `jitkc-tools run --dry-run` turns an sdpa_fwd problem into the kernel's 932 bytes of
kernel arguments through the descriptor alone (op.bind, the tensors' views, lets), compiled for gfx942. Each is
compared byte for byte with the arguments the provider's FlyDSL CDNA engine passes for the same dense graph
(src/engines/kernel_ingestor_engine/packs/FlydslSdpaCdnaCommon.hpp: maskFor, servableStrides,
servableStatsStrides, bshdLayout and the generic kernel's launch() argument list, transcribed below), and the
launch grid with candidateGrid's.

  python3 kernels/attention/tests/check_flydsl_sdpa_cdna_binding.py BUILD [--target gfx942]
"""
import json
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DESC = os.path.join(
    os.path.dirname(HERE), "fwd_prefill_flydsl", "flydsl_sdpa_cdna.jitkcd.json"
)
NO_WINDOW = -(1 << 30)
EXPLICIT = 932  # bytes of explicit kernel arguments

# (what, sdpa_fwd problem, knobs): batch >= 2 and more than one head and row, so no axis has extent 1 (the engine
# gives such an axis stride 0, and jitkc-tools run its packed stride; neither is ever stepped).
SHAPES = [
    (
        "Llama-3-8B prefill, causal, GQA 32/8, LSE",
        {
            "batch": 2,
            "heads_q": 32,
            "heads_kv": 8,
            "seqlen_q": 2048,
            "seqlen_kv": 2048,
            "head_dim_qk": 128,
            "causal": 1,
        },
        {},
    ),
    (
        "Qwen2-7B chunked prefill, causal bottom-right, GQA 28/4, no LSE",
        {
            "batch": 2,
            "heads_q": 28,
            "heads_kv": 4,
            "seqlen_q": 512,
            "seqlen_kv": 1536,
            "head_dim_qk": 128,
            "causal": 1,
            "bottom_right": 1,
            "write_lse": 0,
        },
        {},
    ),
    (
        "Mistral-7B sliding window 4096, causal, GQA 32/8",
        {
            "batch": 2,
            "heads_q": 32,
            "heads_kv": 8,
            "seqlen_q": 8192,
            "seqlen_kv": 8192,
            "head_dim_qk": 128,
            "causal": 1,
            "window_left": 4095,
        },
        {},
    ),
    (
        "SDXL self-attention 64x64 latents, head dim 64, MHA, no LSE",
        {
            "batch": 4,
            "heads_q": 10,
            "heads_kv": 10,
            "seqlen_q": 4096,
            "seqlen_kv": 4096,
            "head_dim_qk": 64,
            "causal": 0,
            "write_lse": 0,
        },
        {"head_dim": 64, "head_dim_v": 64},
    ),
    (
        "Gemma-2-9B prefill, head dim 256, causal, GQA 16/8, scale 1/16",
        {
            "batch": 2,
            "heads_q": 16,
            "heads_kv": 8,
            "seqlen_q": 1024,
            "seqlen_kv": 1024,
            "head_dim_qk": 256,
            "causal": 1,
            "scale": 0.0625,
        },
        {"head_dim": 256, "head_dim_v": 256},
    ),
]


def engine_args(p, ptr, block_m):
    """The engine's generic launch() arguments for a dense graph: [(kind, value)] in kernarg order."""
    b, hq, hk = p["batch"], p["heads_q"], p["heads_kv"]
    hv = p.get("heads_v", hk)
    sq, sk = p["seqlen_q"], p["seqlen_kv"]
    d = p["head_dim_qk"]
    dv = p.get("head_dim_v", d)
    scale = p.get("scale", d**-0.5)
    lse_on = p.get("write_lse", 1)

    def strides(
        seq, heads, hd
    ):  # servableStrides of a packed BSHD operand: (batch, sequence, head)
        return (
            0 if b == 1 else seq * heads * hd,
            hd if seq == 1 else heads * hd,
            0 if heads == 1 else hd,
        )

    qs, os_, ks, vs = (
        strides(sq, hq, d),
        strides(sq, hq, dv),
        strides(sk, hk, d),
        strides(sk, hv, dv),
    )
    # the LSE: servableStatsStrides of a packed [B, H, Sq, 1] output, else the packed default
    lse = (
        (0 if b == 1 else hq * sq, 0 if sq == 1 else 1, 0 if hq == 1 else sq)
        if lse_on
        else (hq * sq, 1, sq)
    )
    # maskFor
    offset, window_lo, causal = 0, NO_WINDOW, bool(p.get("causal"))
    if causal:
        left, right = p.get("window_left", -1), p.get("window_right", 0)
        align = sk - sq if p.get("bottom_right") else 0
        offset = sk - 1 if right < 0 or right > sk - 1 - align else align + right
        if 0 <= left < align + sq - 1:
            window_lo = align - left
        if offset == sk - 1 and window_lo == NO_WINDOW and sq > 1:
            offset, causal = 0, False

    def layout(seq, heads):  # bshdLayout
        return ("layout", (b, seq, heads, d, seq * heads * d, heads * d, d))

    q_l, kv_l = layout(sq, hq), layout(sk, hk)
    o = ptr["o"]
    P = lambda v: ("ptr", v)  # noqa: E731
    I = lambda v: ("i32", v)  # noqa: E731
    args = [
        P(ptr["q"]),
        q_l,
        P(ptr["k"]),
        kv_l,
        P(ptr["v"]),
        kv_l,
        P(o),
        q_l,
        P(ptr["lse"] if lse_on else o),
        q_l,
    ]
    args += [
        I(sq),
        I(sk),
        P(o),
        q_l,
        P(o),
        q_l,
        P(o),
        q_l,
        I(0),
    ]  # seqLensQ, seqLensKv, BlockTable, varlenFlags
    args += [
        ("f32", scale),
        I(hq),
        I(hk),
        I(qs[1]),
        I(ks[1]),
        I(1 if lse_on else 0),
        I(offset),
    ]
    args += [
        I(qs[0]),
        I(qs[2]),
        I(os_[0]),
        I(os_[1]),
        I(os_[2]),
        I(ks[0]),
        I(ks[2]),
        I(window_lo),
    ]
    args += [P(o), q_l, I(0), I(0), I(0)]  # bias, its query / batch / head strides
    args += [
        I(vs[1]),
        I(vs[0]),
        I(vs[2]),
        I(d),
    ]  # V strides, headDimArgument (no v_mask)
    args += [P(o), q_l, P(o), q_l, I(1)]  # WsO, WsLse, splits
    args += [P(o), q_l, I(0), I(0)]  # sink, sinkStride, sinkOn
    args += [
        I(lse[0]),
        I(lse[2]),
        I(lse[1]),
        I(1),
        I(0),
    ]  # LSE batch / head / sequence, bias key stride, f32
    args += [
        P(o),
        q_l,
        P(o),
        q_l,
        P(o),
        q_l,
        P(o),
        q_l,
    ]  # RowOffQ, RowOffKv, DropoutSeed, DropoutOffset
    args += [
        I(0),
        I(0),
        I(0),
        ("f32", 1.0),
        I(hq // hv),
    ]  # offset2 lo / hi, threshold, scale, vGroup
    grid = (b * ((sq + block_m - 1) // block_m) * hq, 1, 1)
    return args, grid, causal


def pack(args):
    """Natural alignment, as the kernel's argument list lays them out (pointer 8, FlydslLayout4 8, i32 / f32 4)."""
    buf = bytearray()
    for kind, v in args:
        fmt, align = {
            "ptr": ("<Q", 8),
            "layout": ("<4i3q", 8),
            "i32": ("<i", 4),
            "f32": ("<f", 4),
        }[kind]
        buf += b"\0" * (-len(buf) % align)
        buf += struct.pack(fmt, *(v if kind == "layout" else (v,)))
    return bytes(buf)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    target = (
        sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "gfx942"
    )
    fails = 0
    for what, prob, knobs in SHAPES:
        cmd = [
            sys.executable,
            os.path.join(B, "tools", "jitkc-tools"),
            "run",
            "--build",
            build,
            "--target",
            target,
            DESC,
        ]
        cmd += [
            "--problem",
            json.dumps(prob),
            "--knobs",
            json.dumps(knobs),
            "--dry-run",
            "--check",
            "none",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            rec = json.loads(r.stdout)
        except ValueError:
            rec = {"error": r.stderr[-500:]}
        if not rec.get("ok"):
            fails += 1
            print("FAIL %s: %s" % (what, json.dumps(rec.get("error"))))
            continue
        block_m = rec["knobs"]["block_m"]
        want_args, want_grid, causal = engine_args(
            prob, rec["kernargs"]["pointers"], block_m
        )
        want = pack(want_args)
        # The segment holds the 932 explicit bytes, then the hidden arguments when the code object reads any
        # (jitkc.num_groups under a work-order knob): HIP fills those at launch, and jitkc packs them as zeros.
        seg = bytes.fromhex(rec["kernargs"]["hex"])
        got, hidden = seg[:EXPLICIT], seg[EXPLICIT:]
        diff = [
            i
            for i in range(max(len(got), len(want)))
            if got[i : i + 1] != want[i : i + 1]
        ]
        ok = (
            not diff
            and len(got) == EXPLICIT
            and not any(hidden)
            and tuple(rec["launch"]["grid"]) == want_grid
            and rec["knobs"]["causal"] == int(causal)
        )
        fails += not ok
        print(
            "%s %s: %d bytes%s, grid %s, causal %s"
            % (
                "PASS" if ok else "FAIL",
                what,
                len(got),
                " identical" if not diff else ", first difference at byte %d" % diff[0],
                rec["launch"]["grid"],
                rec["knobs"]["causal"],
            )
        )
    print("%d failures" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
