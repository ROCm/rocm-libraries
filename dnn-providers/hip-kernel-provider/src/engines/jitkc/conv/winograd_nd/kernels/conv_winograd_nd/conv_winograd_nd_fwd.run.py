# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kernel run spec of conv_winograd_nd_fwd: one launch of one stage (the `stage` knob) against an f64 reference of
that stage. The engine chains the four (filter, then per chunk input, main, output); here each runs alone on random
inputs, so a case checks one transform or the GEMM:

  filter  U[g][p][o][i] = (G f G^T)[p], f = w[g K/G + o][i] (reflected for flip 1)
  input   V[g][p][c][t] = (B^T d B)[p], d the 4x4 dilated patch of tile t of the chunk (taps in the padding are 0)
  main    M[g][p] = U[g][p] V[g][p]
  output  y at the chunk's tiles' outputs = (A^T m A), 0 where the window lies wholly in the padding

Every tensor is passed (the kernel reads and writes them in place), so a stage's untouched tensors must come back
unchanged. Tensors are flat buffers addressed through the stride params: the problem may pass any strides (e.g.
channels-last x_s* / y_s*) within the packed span. The chunk is (n0, r0, tiles): tile r0 of image n0 onwards; the
default is every tile of the problem.
"""
import numpy as np

OP = "dot"
PROBLEM = {
    "N": 2,
    "C": 6,
    "K": 10,
    "G": 2,
    "H": 17,
    "W": 19,
    "pad_h": 2,
    "pad_w": 4,
    "dil_h": 2,
    "dil_w": 4,
}
DERIVED = {
    "P": "H + 2 * pad_h - 2 * dil_h",
    "Q": "W + 2 * pad_w - 2 * dil_w",
    "flip": "0",
    "n0": "0",
    "r0": "0",
    "nd_per": "min(dil_h, P) * ceil_div(ceil_div(P, dil_h), 2) * min(dil_w, Q) * ceil_div(ceil_div(Q, dil_w), 2)",
    "tiles": "(N - n0) * nd_per - r0",
    "x_sn": "C * H * W",
    "x_sc": "H * W",
    "x_sh": "W",
    "x_sw": "1",
    "w_sk": "(C // G) * 9",
    "w_sc": "9",
    "w_sh": "3",
    "w_sw": "1",
    "y_sn": "K * P * Q",
    "y_sk": "P * Q",
    "y_sp": "Q",
    "y_sq": "1",
}
TENSORS = {
    "x": "N * C * H * W",
    "w": "K * (C // G) * 9",
    "y": "N * K * P * Q",
    "u": "G * 16 * (K // G) * (C // G)",
    "v": "G * 16 * (C // G) * tiles",
    "mw": "G * 16 * (K // G) * tiles",
}
OUTPUTS = {"u": "dot", "v": "dot", "mw": "dot", "y": "dot"}
REDUCTION = {"u": "9", "v": "16", "mw": "C // G", "y": "16"}

# F(2,3) (Lavin): B^T, G, A^T.
BT = np.array(
    [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.float64
)
GM = np.array(
    [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], dtype=np.float64
)
AT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=np.float64)


def _cdiv(a, b):
    return -(-a // b)


def _tiling(p):
    """Residue classes and tiles along H and W (the descriptor's lets rh, rw, ath, atw)."""
    rh, rw = min(p["dil_h"], p["P"]), min(p["dil_w"], p["Q"])
    return (
        rh,
        rw,
        rh * _cdiv(_cdiv(p["P"], p["dil_h"]), 2),
        rw * _cdiv(_cdiv(p["Q"], p["dil_w"]), 2),
    )


def _origins(p):
    """(image, first output row, first output column) of each tile of the chunk."""
    rh, rw, ath, atw = _tiling(p)
    per = ath * atw
    out = []
    for t in range(p["tiles"]):
        q = p["r0"] + t
        img = p["n0"] + q // per
        rem = q % per
        qh, qw = rem // atw, rem % atw
        out.append(
            (
                img,
                qh % rh + 2 * p["dil_h"] * (qh // rh),
                qw % rw + 2 * p["dil_w"] * (qw // rw),
            )
        )
    return out


def reference(t, p, k):
    res = {n: np.array(t[n], dtype=np.float64) for n in ("u", "v", "mw", "y")}
    G, C, K = p["G"], p["C"], p["K"]
    cgi, cgo = C // G, K // G
    T = p["tiles"]
    stage = k["stage"]
    if stage == "filter":
        w = t["w"]
        u = res["u"].reshape(G, 16, cgo, cgi)
        for g in range(G):
            for o in range(cgo):
                for i in range(cgi):
                    f = np.empty((3, 3))
                    for r in range(3):
                        for s in range(3):
                            rr, ss = (2 - r, 2 - s) if p["flip"] else (r, s)
                            f[r, s] = w[
                                (g * cgo + o) * p["w_sk"]
                                + i * p["w_sc"]
                                + rr * p["w_sh"]
                                + ss * p["w_sw"]
                            ]
                    u[g, :, o, i] = (GM @ f @ GM.T).reshape(16)
    elif stage == "input":
        x = t["x"]
        v = res["v"].reshape(G, 16, cgi, T)
        for ti, (img, oh, ow) in enumerate(_origins(p)):
            for ch in range(C):
                d = np.zeros((4, 4))
                for i in range(4):
                    yy = oh - p["pad_h"] + i * p["dil_h"]
                    if yy < 0 or yy >= p["H"]:
                        continue
                    for j in range(4):
                        xx = ow - p["pad_w"] + j * p["dil_w"]
                        if 0 <= xx < p["W"]:
                            d[i, j] = x[
                                img * p["x_sn"]
                                + ch * p["x_sc"]
                                + yy * p["x_sh"]
                                + xx * p["x_sw"]
                            ]
                v[ch // cgi, :, ch % cgi, ti] = (BT @ d @ BT.T).reshape(16)
    elif stage == "main":
        u = np.asarray(t["u"], dtype=np.float64).reshape(G, 16, cgo, cgi)
        v = np.asarray(t["v"], dtype=np.float64).reshape(G, 16, cgi, T)
        res["mw"] = np.einsum("gpoc,gpct->gpot", u, v).reshape(-1)
    elif stage == "output":
        m = np.asarray(t["mw"], dtype=np.float64).reshape(G, 16, cgo, T)
        y = res["y"]

        def live(o, dil, pad, extent):
            return any(0 <= o - pad + r * dil < extent for r in range(3))

        for ti, (img, oh, ow) in enumerate(_origins(p)):
            for ch in range(K):
                out = AT @ m[ch // cgo, :, ch % cgo, ti].reshape(4, 4) @ AT.T
                for i in range(2):
                    yy = oh + i * p["dil_h"]
                    if yy >= p["P"]:
                        continue
                    for j in range(2):
                        xx = ow + j * p["dil_w"]
                        if xx >= p["Q"]:
                            continue
                        ok = live(yy, p["dil_h"], p["pad_h"], p["H"]) and live(
                            xx, p["dil_w"], p["pad_w"], p["W"]
                        )
                        y[
                            img * p["y_sn"]
                            + ch * p["y_sk"]
                            + yy * p["y_sp"]
                            + xx * p["y_sq"]
                        ] = (out[i, j] if ok else 0.0)
    return res
