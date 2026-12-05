# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Float64 references of the operation library (ops/*.json names them) and of run files: plain definitions,
independent of every kernel. An operation's reference takes (t, p): t = its input tensors as float64 arrays in
the operation's logical axis order, p = its role values; a torch reference takes (t, p, torch) with float64 CPU
tensors. Both return {output role: array} in logical order."""
import numpy as np


def conv_ndhwc(x, w, groups, stride, pad, dil, out_spatial):
    """x [N, D, H, W, C], w [K, T, R, S, C/G] -> y [N, Z, P, Q, K]; stride/pad/dil are (d, h, w) triples."""
    N, D, H, W, C = x.shape
    K, T, R, S, Cg = w.shape
    Z, P, Q = out_spatial
    G = groups
    Kg = K // G
    xp = np.pad(
        x, ((0, 0), (pad[0], pad[0]), (pad[1], pad[1]), (pad[2], pad[2]), (0, 0))
    )
    y = np.zeros((N, Z, P, Q, K))
    for t in range(T):
        for r in range(R):
            for s in range(S):
                d0, h0, w0 = t * dil[0], r * dil[1], s * dil[2]
                xs = xp[
                    :,
                    d0 : d0 + stride[0] * (Z - 1) + 1 : stride[0],
                    h0 : h0 + stride[1] * (P - 1) + 1 : stride[1],
                    w0 : w0 + stride[2] * (Q - 1) + 1 : stride[2],
                    :,
                ]
                for g in range(G):
                    y[..., g * Kg : (g + 1) * Kg] += np.einsum(
                        "nzpqc,kc->nzpqk",
                        xs[..., g * Cg : (g + 1) * Cg],
                        w[g * Kg : (g + 1) * Kg, t, r, s, :],
                    )
    return y


def attention_bshd(
    q, k, v, scale, causal, bottom_right=0, window_left=-1, window_right=0
):
    """q [B, Sq, Hq, Dqk], k [B, Sk, Hkv, Dqk], v [B, Sk, Hkv, Dv] -> (o [B, Sq, Hq, Dv], lse [B, Hq, Sq]).
    causal: key j is visible from query i when diag - window_left <= j <= diag + window_right
    (diag = i, or i + Sk - Sq bottom-right; a negative window is unbounded). Fully masked rows: o = 0, lse = -inf.
    """
    # One (batch, head) slice at a time with BLAS products: the same math as one einsum over every head,
    # with an Sq x Sk score matrix per slice instead of B x Hq x Sq x Sk (production-size prefill fits).
    B, Sq, Hq, _ = q.shape
    Sk, Hkv = k.shape[1], k.shape[2]
    gk, gv = Hq // Hkv, Hq // v.shape[2]
    vis = None
    if causal:
        i = np.arange(Sq)[:, None] + (Sk - Sq if bottom_right else 0)
        j = np.arange(Sk)[None, :]
        vis = np.ones((Sq, Sk), dtype=bool)
        if window_right >= 0:
            vis &= j <= i + window_right
        if window_left >= 0:
            vis &= j >= i - window_left
    o = np.zeros((B, Sq, Hq, v.shape[3]))
    lse = np.zeros((B, Hq, Sq))
    for b in range(B):
        for h in range(Hq):
            s = np.matmul(q[b, :, h, :], k[b, :, h // gk, :].T) * scale
            if vis is not None:
                s = np.where(vis, s, -np.inf)
            m = np.max(s, axis=-1, keepdims=True) if Sk else np.full((Sq, 1), -np.inf)
            mz = np.where(np.isfinite(m), m, 0.0)
            e = np.exp(s - mz)
            ssum = e.sum(-1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                p = np.where(ssum > 0, e / np.where(ssum > 0, ssum, 1), 0.0)
                lse[b, h] = np.where(
                    ssum[:, 0] > 0,
                    mz[:, 0] + np.log(np.where(ssum[:, 0] > 0, ssum[:, 0], 1)),
                    -np.inf,
                )
            o[b, :, h, :] = np.matmul(p, v[b, :, h // gv, :])
    return o, lse


# ------------------------------------------------------------------------------------- operations
def add(t, p):
    return {"c": t["a"] + t["b"]}


def add_torch(t, p, torch):
    return {"c": torch.add(t["a"], t["b"])}


def copy(t, p):
    return {"y": t["x"].copy()}


def copy_torch(t, p, torch):
    return {"y": t["x"].clone()}


def transpose(t, p):
    return {"y": np.swapaxes(t["x"], 1, 2).copy()}


def transpose_torch(t, p, torch):
    return {"y": t["x"].transpose(1, 2).contiguous()}


def split_reduce(t, p):
    y = p["alpha"] * t["p"].sum(axis=0)
    if p["beta"] != 0:
        y = y + p["beta"] * t["y"]
    return {"y": y}


def split_reduce_torch(t, p, torch):
    y = p["alpha"] * t["p"].sum(dim=0)
    if p["beta"] != 0:
        y = y + p["beta"] * t["y"]
    return {"y": y}


def _bf16_bits(f):
    """f32 array -> bf16 bits (uint32): round to nearest even; an infinity stays infinite, a NaN stays a NaN (the
    quiet bit 0x40 set when its payload lies only in the low half)."""
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    special = (u >> 16) | np.where((u & 0xFFFF) != 0, np.uint32(0x40), np.uint32(0))
    rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return np.where((u & 0x7F800000) == 0x7F800000, special, rounded).astype(np.uint32)


def _bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf16x3_parts(x, pattern):
    """x [O, G, C, I] -> [O, G, 3, C, I]: block p is the high part (kind 0), the low part (1: bf16 of x - hi, 0
    where that is NaN) or the high part with infinities zeroed (2), kind = (pattern >> 2p) & 3.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        f = x.astype(np.float32)
        hi = _bf16_bits(f)
        r = f - _bf16_value(hi)
    lo = _bf16_bits(np.where(np.isnan(r), np.float32(0), r))
    fin = np.where((hi & 0x7FFF) == 0x7F80, np.uint32(0), hi)
    parts = {0: hi, 1: lo, 2: fin}
    blocks = [_bf16_value(parts[(int(pattern) >> (2 * k)) & 3]) for k in range(3)]
    return np.stack(blocks, axis=2).astype(np.float64)


def bf16x3_split(t, p):
    return {
        "a_split": _bf16x3_parts(t["a"], p["pattern_a"]),
        "b_split": _bf16x3_parts(t["b"], p["pattern_b"]),
    }


def _bf16_bits_torch(f, torch):
    """_bf16_bits with torch's bit views (int64 arithmetic on the f32 bits)."""
    u = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    special = (u >> 16) | torch.where((u & 0xFFFF) != 0, 0x40, 0)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return torch.where((u & 0x7F800000) == 0x7F800000, special, rounded) & 0xFFFF


def _bf16x3_parts_torch(x, pattern, torch):
    def value(b):
        w = b << 16
        return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).view(torch.float32)

    f = x.to(torch.float32)
    hi = _bf16_bits_torch(f, torch)
    r = f - value(hi)
    lo = _bf16_bits_torch(torch.where(torch.isnan(r), torch.zeros_like(r), r), torch)
    fin = torch.where((hi & 0x7FFF) == 0x7F80, torch.zeros_like(hi), hi)
    parts = {0: hi, 1: lo, 2: fin}
    blocks = [value(parts[(int(pattern) >> (2 * k)) & 3]) for k in range(3)]
    return torch.stack(blocks, dim=2).to(torch.float64)


def bf16x3_split_torch(t, p, torch):
    return {
        "a_split": _bf16x3_parts_torch(t["a"], p["pattern_a"], torch),
        "b_split": _bf16x3_parts_torch(t["b"], p["pattern_b"], torch),
    }


def _softmax_mask(p):
    if not p.get("causal"):
        return None
    r = np.arange(p["rows"])[:, None] % p["q_len"]
    return np.arange(p["cols"])[None, :] > r


def softmax(t, p):
    x = t["x"].copy()
    m = _softmax_mask(p)
    if m is not None:
        x[m] = -np.inf
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return {"y": e / e.sum(axis=1, keepdims=True)}


def softmax_torch(t, p, torch):
    x = t["x"].clone()
    m = _softmax_mask(p)
    if m is not None:
        x[torch.from_numpy(m)] = float("-inf")
    return {"y": torch.softmax(x, dim=1)}


def rmsnorm(t, p):
    x = t["x"]
    inv = 1.0 / (((x * x).mean(axis=1, keepdims=True) + p["eps"]) ** 0.5)
    return {"y": x * inv * t["gamma"][None, :]}


def rmsnorm_torch(t, p, torch):
    return {
        "y": torch.nn.functional.rms_norm(t["x"], (p["cols"],), t["gamma"], p["eps"])
    }


def layernorm(t, p):
    x = t["x"]
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    return {
        "y": (x - mu) / np.sqrt(var + p["eps"]) * t["gamma"][None, :]
        + t["beta"][None, :]
    }


def layernorm_torch(t, p, torch):
    return {
        "y": torch.nn.functional.layer_norm(
            t["x"], (p["cols"],), t["gamma"], t["beta"], p["eps"]
        )
    }


def gemm(t, p):
    return {"c": t["a"] @ t["b"]}


def gemm_torch(t, p, torch):
    return {"c": t["a"] @ t["b"]}


def conv2d_fwd(t, p):
    x = np.transpose(t["x"], (0, 2, 3, 1))[:, None]  # [N, 1, H, W, C]
    w = np.transpose(t["w"], (0, 2, 3, 1))[:, None]  # [K, 1, R, S, C/G]
    y = conv_ndhwc(
        x,
        w,
        p["G"],
        (1, p["stride_h"], p["stride_w"]),
        (0, p["pad_h"], p["pad_w"]),
        (1, p["dil_h"], p["dil_w"]),
        (1, p["P"], p["Q"]),
    )
    return {"y": np.transpose(y[:, 0], (0, 3, 1, 2))}


def conv2d_fwd_torch(t, p, torch):
    y = torch.nn.functional.conv2d(
        t["x"],
        t["w"],
        stride=(p["stride_h"], p["stride_w"]),
        padding=(p["pad_h"], p["pad_w"]),
        dilation=(p["dil_h"], p["dil_w"]),
        groups=p["G"],
    )
    return {"y": y}


def conv3d_fwd(t, p):
    y = conv_ndhwc(
        np.transpose(t["x"], (0, 2, 3, 4, 1)),
        np.transpose(t["w"], (0, 2, 3, 4, 1)),
        p["G"],
        (p["stride_d"], p["stride_h"], p["stride_w"]),
        (p["pad_d"], p["pad_h"], p["pad_w"]),
        (p["dil_d"], p["dil_h"], p["dil_w"]),
        (p["Z"], p["P"], p["Q"]),
    )
    return {"y": np.transpose(y, (0, 4, 1, 2, 3))}


def conv3d_fwd_torch(t, p, torch):
    y = torch.nn.functional.conv3d(
        t["x"],
        t["w"],
        stride=(p["stride_d"], p["stride_h"], p["stride_w"]),
        padding=(p["pad_d"], p["pad_h"], p["pad_w"]),
        dilation=(p["dil_d"], p["dil_h"], p["dil_w"]),
        groups=p["G"],
    )
    return {"y": y}


def sdpa_fwd(t, p):
    bshd = [np.transpose(t[n], (0, 2, 1, 3)) for n in ("q", "k", "v")]
    o, lse = attention_bshd(
        *bshd,
        p["scale"],
        bool(p["causal"]),
        p["bottom_right"],
        p["window_left"],
        p["window_right"],
    )
    return {"o": np.transpose(o, (0, 2, 1, 3)), "lse": lse}


def sdpa_fwd_torch(t, p, torch):
    q, k, v = t["q"], t["k"], t["v"]
    k = k.repeat_interleave(p["heads_q"] // p["heads_kv"], 1)
    v = v.repeat_interleave(p["heads_q"] // p["heads_v"], 1)
    s = (q @ k.transpose(-1, -2)) * p["scale"]
    if p["causal"]:
        sq, sk = p["seqlen_q"], p["seqlen_kv"]
        i = torch.arange(sq)[:, None] + (sk - sq if p["bottom_right"] else 0)
        j = torch.arange(sk)[None, :]
        vis = torch.ones(sq, sk, dtype=torch.bool)
        if p["window_right"] >= 0:
            vis &= j <= i + p["window_right"]
        if p["window_left"] >= 0:
            vis &= j >= i - p["window_left"]
        s = s.masked_fill(~vis, float("-inf"))
    lse = torch.logsumexp(s, -1)
    o = torch.nan_to_num(torch.softmax(s, -1)) @ v
    return {"o": o, "lse": lse}
