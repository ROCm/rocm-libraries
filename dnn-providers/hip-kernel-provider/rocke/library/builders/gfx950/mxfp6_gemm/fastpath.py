# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fast measurement path of the library harness (``libbench`` manifests with ``"fast": true``).

The kernel runs for microseconds, so the cost of a cell must be the kernel's, not the harness's. Same correctness bar
as the original path (integer set bit-exact, Gaussian / uniform sets within the scaled-MFMA tolerance, every launch
deterministic, twin bitwise, mutants must fail), with every per-cell overhead removed:

* **operands**: generated once per (problem, data set, source, format) and cached on node-local disk + a shared
  directory (``LIBBENCH_DATA_SHARED``), see :class:`libbench.Data`;
* **packed device images**: packed and uploaded once per (problem, data set, source count, operand layouts) and kept
  on the GPU across cells (:class:`DevInputs`, LRU under a byte budget); the timing rotation sets are device-side
  copies of that one image (no host re-pack per set);
* **reference**: computed on the GPU in float64 (decode + two float64 GEMMs: ``A B^T`` and ``|A| |B|^T``), once per
  (problem, data set, source, format), kept on the GPU; the output is compared on the GPU (no D2H of C, no host
  float64 work). The ``order<s>`` split-K set keeps its host check (its expected output is not a float64 product);
* **mutants**: once per code object (persisted by build id in ``LIBBENCH_VERIFY_CACHE``), never per problem;
* **timing**: interleaved batches of launches bracketed by GPU events (arms shuffled per round, two rounds in flight
  so the GPU never idles between batches), stopped adaptively when every arm's 95 % CI half-width of the mean batch
  time is below ``fast_ci`` (default 0.5 %) or the per-arm budget (``fast_budget_ms``: screen 40, confirm 300) is
  spent; cold-start (post-idle) rounds only in the confirm stage (``cold_rounds``, default 3).

Torch (the same HIP runtime library as rocKE's ``Runtime``: ``ROCKE_HIP_LIB`` is torch's ``libamdhip64``) provides
the device buffers, the float64 GEMMs and the reductions; kernels are launched by rocKE on the null stream, which is
torch's default stream, so every operation is ordered.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

_TORCH = None


def torch():
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415 -- only GPU workers of fast runs import torch

        if not _t.cuda.is_available():
            raise RuntimeError("fast path: torch sees no GPU (HIP)")
        _TORCH = _t
    return _TORCH


class LRU:
    """Byte-budgeted LRU of device objects: ``get(key, make, nbytes_of)``."""

    def __init__(self, budget_bytes: int):
        self.budget, self.used, self.d = budget_bytes, 0, OrderedDict()

    def get(self, key, make: Callable[[], object], nbytes: Callable[[object], int]):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key][0]
        v = make()
        n = int(nbytes(v))
        while self.d and self.used + n > self.budget:
            _, (_, m) = self.d.popitem(last=False)
            self.used -= m
        self.d[key] = (v, n)
        self.used += n
        return v

    def clear(self) -> None:
        self.d.clear()
        self.used = 0


def _tbytes(obj) -> int:
    t = torch()
    if isinstance(obj, t.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, Mapping):
        return sum(_tbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tbytes(v) for v in obj)
    return 0


class FastState:
    """Per-process (GPU worker) device caches of the fast path: packed images, rotation copies, references, C."""

    def __init__(self):
        gb = float(os.environ.get("LIBBENCH_FAST_CACHE_GB", "48"))
        self.inputs = LRU(int(gb * 0.6e9))
        self.refs = LRU(int(gb * 0.3e9))
        self.cbuf = LRU(int(gb * 0.1e9) + (1 << 30))
        self.lut: Dict[str, object] = {}


_STATE: Optional[FastState] = None


def state() -> FastState:
    global _STATE
    if _STATE is None:
        _STATE = FastState()
    return _STATE


# ------------------------------------------------------------------ GPU reference


def decode_gpu(op, fmt: str):
    """float64 values ``[rows, K]`` of an operand on the GPU (as ``layout.decode_operand``)."""
    from kernels.gfx950.mxfp6_gemm import layout as L

    t = torch()
    st = state()
    if fmt not in st.lut:
        st.lut[fmt] = t.tensor(L.FMT_VALUES[fmt], dtype=t.float64, device="cuda")
    rows, k = op.rows, op.k
    codes = t.from_numpy(np.ascontiguousarray(op.codes)).cuda().view(rows, k // 4, 3).to(t.int32)
    w = codes[..., 0] | (codes[..., 1] << 8) | (codes[..., 2] << 16)
    c = t.stack([(w >> (6 * i)) & 63 for i in range(4)], dim=-1).view(rows, k)
    del codes, w
    v = st.lut[fmt][c.long()]
    del c
    sc = t.from_numpy(np.ascontiguousarray(op.scales)).cuda().to(t.float64)
    sc = t.pow(2.0, sc - 127.0).repeat_interleave(32, dim=1)[:, :k]
    v.mul_(sc)
    return v


def reference_gpu(data, dist: str, fmt: str, m: int, n: int, k: int, src: int, exact: bool):
    """The problem's reference on the GPU, cached per (dist, fmt, m, n, k, source): exact sets -> the bf16 RNE bits of
    the float64 product (int16 ``[m, n]``); others -> (float64 product, float32 tolerance
    ``2^-11 sum|terms| + 2^-8 |ref|``)."""
    t = torch()
    key = ("ref", data.seed, dist, fmt, m, n, k, src, exact)

    def make():
        from builders.gfx950.mxfp6_gemm.libbench import _ph

        a, b = data.operands(dist, fmt, m, n, k, src)
        with _ph("reference"):
            A = decode_gpu(a, fmt)
            Bv = decode_gpu(b, fmt)
            C = A @ Bv.T
            if exact:
                want = C.to(t.float32).to(t.bfloat16).view(t.int16)
                del A, Bv, C
                return {"want": want}
            A.abs_()
            Bv.abs_()
            S = A @ Bv.T
            del A, Bv
            tol = (S * 2.0 ** -11 + C.abs() * 2.0 ** -8 + 1e-30).to(t.float32)
            del S
            return {"C": C, "tol": tol}

    return state().refs.get(key, make, _tbytes)


def check_gpu(data, out, dist: str, fmt: str, m: int, n: int, k: int, n_src: int, gc=None) -> dict:
    """Every entry of ``out`` (int16 ``[batch, m, n]`` bf16 bits, on the GPU) against its source's reference (with
    the cell's runtime-contract epilogue applied to it when ``gc`` has one)."""
    if gc is not None and getattr(gc, "epi", None):
        return check_epi(data, out, dist, fmt, m, n, k, n_src, gc)
    from builders.gfx950.mxfp6_gemm.libbench import _ph

    t = torch()
    exact = dist == "int"
    with _ph("check"):
        batch = out.shape[0]
        bad, n_tot, worst, finite, bad_entries = 0, 0, 0.0, True, []
        for s in range(min(n_src, batch)):
            o = out[s::n_src]
            ref = reference_gpu(data, dist, fmt, m, n, k, s, exact)
            f = (o.to(t.int32) << 16).view(t.float32)
            fin = bool(t.isfinite(f).all())
            finite &= fin
            if exact:
                badm = o != ref["want"].unsqueeze(0)
            else:
                err = (f.to(t.float64) - ref["C"].unsqueeze(0)).abs()
                tol = ref["tol"].unsqueeze(0)
                badm = ~(err <= tol)
                r = err / tol
                r = t.nan_to_num(r, nan=float("inf"))
                worst = max(worst, float(r.max()))
            per_entry = badm.flatten(1).sum(dim=1).cpu().tolist()
            for j, nb in enumerate(per_entry):
                if nb:
                    bad_entries.append(s + j * n_src)
            bad += int(sum(per_entry))
            n_tot += o.numel()
    r = {"pass": bad == 0 and finite, "bad": bad, "n": n_tot, "finite": finite, "bad_entries": sorted(bad_entries)[:16],
         "exact": exact, "gpu_check": True}
    if not exact:
        r["worst_err_over_tol"] = worst
    return r


# ------------------------------------------------------------------ runtime-contract epilogue

#: activations of the runtime contract (hipBLASLt / TensileLite names): float64 reference on the GPU, Lipschitz bound
#: (tolerance propagation) and whether the integer set stays bit-exact through it (piecewise-linear, power-of-two
#: or integer parameters)
def _act_ref(name: str, x, a0: float, a1: float):
    t = torch()
    if name == "none":
        return x
    if name == "relu":
        return t.clamp_min(x, 0.0)
    if name == "abs":
        return x.abs()
    if name == "leakyrelu":
        return t.where(x >= 0, x, x * a0)
    if name == "clippedrelu":  # hipBLASLt: min(max(x, 0), a0) (a0: the threshold)
        return t.clamp(x, 0.0, a0)
    if name == "clamp":  # hipBLASLt: max(a0, min(y, a1))
        return t.clamp_min(t.clamp_max(x, a1), a0)
    if name == "sigmoid":
        return t.sigmoid(x)
    if name == "tanh":
        return t.tanh(x)
    if name in ("silu", "swish"):
        return x * t.sigmoid(x)
    if name == "gelu":  # the tanh form (TensileLite / hipBLASLt)
        return 0.5 * x * (1.0 + t.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
    raise ValueError(f"unknown activation {name!r}")


ACT_LIPSCHITZ = {"none": 1.0, "relu": 1.0, "abs": 1.0, "leakyrelu": 1.0, "clippedrelu": 1.0, "clamp": 1.0,
                 "sigmoid": 0.25, "tanh": 1.0, "silu": 1.1, "swish": 1.1, "gelu": 1.13}
ACT_EXACT = {"none", "relu", "abs", "clippedrelu", "clamp", "leakyrelu"}


def _pow2(x: float) -> bool:
    return x != 0 and math.frexp(abs(x))[0] == 0.5


def epi_exact(epi: Mapping, dist: str) -> bool:
    """The integer set stays bit-exact through this epilogue: alpha a power of two, integer beta / C / bias, a
    piecewise-linear activation with power-of-two / integer parameters (every fp32 step exact)."""
    if dist != "int":
        return False
    act = epi.get("act", "none")
    if act not in ACT_EXACT:
        return False
    a, b = float(epi.get("alpha", 1.0)), float(epi.get("beta", 0.0))
    params = [float(epi.get("act_arg0", 0.0)), float(epi.get("act_arg1", 0.0))]
    if act == "leakyrelu" and not _pow2(params[0]):
        return False
    if act in ("clamp", "clippedrelu") and any(x != int(x) for x in params):
        return False
    return _pow2(a) and b == int(b)


def check_epi(data, out, dist: str, fmt: str, m: int, n: int, k: int, n_src: int, gc) -> dict:
    """``D = act(alpha * A B^T + beta * C + bias)`` (hipBLASLt order; bias over N by default) against the float64
    reference: bit-exact where :func:`epi_exact` holds, else within the propagated tolerance
    ``L_act (|alpha| tol_acc + 2^-11 (|beta C| + |bias|)) + 2^-8 |ref| + 2^-24``."""
    from builders.gfx950.mxfp6_gemm.libbench import _ph

    t = torch()
    e = gc.epi
    exact = epi_exact(e, dist)
    alpha, beta = float(e.get("alpha", 1.0)), float(e.get("beta", 0.0))
    act, a0, a1 = str(e.get("act", "none")), float(e.get("act_arg0", 0.0)), float(e.get("act_arg1", 0.0))
    lip = ACT_LIPSCHITZ.get(act, 1.0)
    zero_sign = 0
    with _ph("check"):
        batch = out.shape[0]
        bad, n_tot, worst, finite, bad_entries = 0, 0, 0.0, True, []
        for s in range(min(n_src, batch)):
            o = out[s::n_src]
            ref = reference_gpu(data, dist, fmt, m, n, k, s, False)
            x = alpha * ref["C"].unsqueeze(0)
            tol = abs(alpha) * ref["tol"].to(t.float64).unsqueeze(0)
            if beta != 0.0:
                cin = (gc.cin[s::n_src].to(t.int32) << 16).view(t.float32).to(t.float64)
                x = x + beta * cin
                tol = tol + 2.0 ** -11 * (beta * cin).abs()
            if e.get("bias"):
                bv = gc.bias.to(t.float64)
                bv = bv.view(1, 1, -1) if e.get("bias_dim", "n") == "n" else bv.view(1, -1, 1)
                x = x + bv
                tol = tol + 2.0 ** -11 * bv.abs()
            y = _act_ref(act, x, a0, a1)
            f = (o.to(t.int32) << 16).view(t.float32)
            finite &= bool(t.isfinite(f).all())
            if exact:
                want = y.to(t.float32).to(t.bfloat16).view(t.int16)
                neq = o != want
                # bit-exact includes the sign of zero (hipBLASLt adds beta C / bias only when on: -0 stays -0);
                # the +0 / -0 mismatches are also counted apart (zero_sign) as a diagnostic
                zs = neq & ((o & 0x7FFF) == 0) & ((want & 0x7FFF) == 0)
                zero_sign += int(zs.sum())
                badm = neq
            else:
                tol = lip * tol + 2.0 ** -8 * y.abs() + 2.0 ** -24
                err = (f.to(t.float64) - y).abs()
                badm = ~(err <= tol)
                worst = max(worst, float(t.nan_to_num(err / tol, nan=float("inf")).max()))
            per_entry = badm.flatten(1).sum(dim=1).cpu().tolist()
            for j, nb in enumerate(per_entry):
                if nb:
                    bad_entries.append(s + j * n_src)
            bad += int(sum(per_entry))
            n_tot += o.numel()
    r = {"pass": bad == 0 and finite, "bad": bad, "n": n_tot, "finite": finite, "bad_entries": sorted(bad_entries)[:16],
         "exact": exact, "gpu_check": True, "epi": dict(e), "zero_sign": zero_sign}
    if not exact:
        r["worst_err_over_tol"] = worst
    return r


# ------------------------------------------------------------------ device inputs


class FastGpuCell:
    """The fast path's per-cell device state (same interface as ``libbench.GpuCell``): inputs come from the
    process-wide cache (packed + uploaded once per problem / data set / layouts), rotation sets are device copies,
    the C buffer is shared per problem shape, ``run_once`` returns the output on the GPU."""

    def __init__(self, rt, L, mod, data, cell: Mapping, man: Mapping):
        t = torch()
        self.rt, self.L, self.mod, self.data, self.cell, self.man = rt, L, mod, data, cell, man
        p = cell["problem"]
        self.batch, self.m, self.n, self.k = int(p["batch"]), int(p["m"]), int(p["n"]), int(p["k"])
        self.rot = max(1, int(p.get("rotate", 1)))
        self.flop = 2.0 * self.batch * self.m * self.n * self.k
        self.ct = state().cbuf.get(("c", self.batch, self.m, self.n),
                                   lambda: t.empty((self.batch, self.m, self.n), dtype=t.int16, device="cuda"), _tbytes)
        self.c = self.ct.data_ptr()
        self.private_a = bool(cell.get("pre"))  # am lane: the transpose writes the canonical A: a per-cell copy
        self.own: List[object] = []
        self._priv: Dict[tuple, object] = {}
        self._sk: Dict[str, dict] = {}
        self.epi: Dict[str, object] = dict(p.get("epi") or {})
        self.sk: Dict[str, object] = dict(p.get("sk") or {})
        self.cin = None  # epilogue C input (bf16 bits, int16 [batch, m, n]); alias mode: the D buffer is pre-filled
        self.bias = None
        if self.epi:
            self.epi_tensors()

    def epi_tensors(self) -> None:
        """Deterministic epilogue operands per problem: small integers (-4..4: exact through the fp32 epilogue on
        the integer set, ordinary values on the others); C bf16, bias bf16 / f32."""
        t = torch()
        g = t.Generator(device="cuda")
        g.manual_seed((self.batch * 1000003 + self.m * 10007 + self.n * 101 + self.k) & 0x7FFFFFFF)

        def vals(shape):
            return t.randint(-4, 5, shape, generator=g, device="cuda").to(t.float32)

        if float(self.epi.get("beta", 0.0)) != 0.0:
            self.cin = vals((self.batch, self.m, self.n)).to(t.bfloat16).view(t.int16).contiguous()
        if self.epi.get("bias"):
            nb = self.n if self.epi.get("bias_dim", "n") == "n" else self.m
            dt = t.float32 if self.epi.get("bias_type", "bf16") == "f32" else t.bfloat16
            self.bias = vals((nb,)).to(dt).contiguous()

    def contract_args(self, arm: str, spec) -> Optional[dict]:
        """The runtime-contract keyword arguments of this cell's launch (None: a plain GEMM cell)."""
        if not self.epi and not self.sk:
            return None
        kw: Dict[str, object] = {}
        if self.epi:
            e = self.epi
            alias = e.get("c", "sep") == "alias"
            kw.update(alpha=float(e.get("alpha", 1.0)), beta=float(e.get("beta", 0.0)),
                      act=str(e.get("act", "none")), act_arg0=float(e.get("act_arg0", 0.0)),
                      act_arg1=float(e.get("act_arg1", 0.0)))
            if float(e.get("beta", 0.0)) != 0.0:
                kw["c_in"] = self.c if alias else (self.cin.data_ptr() if self.cin is not None else 0)
            if e.get("bias"):
                kw.update(bias=self.bias.data_ptr() if self.bias is not None else 0,
                          bias_type=str(e.get("bias_type", "bf16")), bias_dim=str(e.get("bias_dim", "n")))
        if self.sk:
            kw["sk_split"] = int(self.sk.get("split", 1))
            if "grid" in self.sk:
                kw["sk_grid"] = int(self.sk["grid"])
            kw.update(self.sk_buffers(arm, spec))
        return kw

    def _runtime_images(self, spec) -> bool:
        """A runtime-contract object (rt_tail loop + k_tail): images from library.runtime_images (B and the scale
        images zero-padded to rt_img_tiles(K) K tiles, canonical A per the object, its lda)."""
        if getattr(spec, "rt_tail", "") != "loop" or not getattr(spec, "k_tail", False):
            return False
        from kernels.gfx950.mxfp6_gemm import library as LBK

        return hasattr(LBK, "runtime_images")

    def _key(self, spec, dist: str, n_src: int) -> tuple:
        mod = self.mod
        rti = (("rti", spec.canon_ring, getattr(spec, "canon_rsrc_once", False)),) if self._runtime_images(spec) else ()
        return rti + (self.batch, self.m, self.n, self.k, dist, spec.elem_fmt, n_src, mod.operand_layout_of(spec, "A"),
                mod.operand_layout_of(spec, "B"), mod.scale_layout_of(spec, "A"), mod.scale_layout_of(spec, "B"),
                spec.tile_m, spec.tile_n, spec.atom) + ((True,) if getattr(spec, "m_mask", False) else ()) + (
                    ("kt",) if getattr(spec, "k_tail", False) else ()) + (
                    (("wm",) + tuple(map(tuple, mod.wmajor_slices(spec))),) if getattr(spec, "b_wmajor", False)
                    else ())

    def _image(self, key, spec, dist: str, n_src: int) -> dict:
        from builders.gfx950.mxfp6_gemm.libbench import _ph

        t = torch()

        ki = 1 if key and isinstance(key[0], tuple) and key[0][:1] == ("rti",) else 0
        lda = 0

        def make():
            nonlocal lda
            L = self.L
            imgs = []
            with _ph("pack"):
                for s in range(n_src):
                    a, b = self.data.operands(dist, spec.elem_fmt, self.m, self.n, self.k, s)
                    if ki:  # runtime contract: the library's images + lda
                        from kernels.gfx950.mxfp6_gemm import library as LBK

                        ai, bi, sai, sbi, lda = LBK.runtime_images(spec, a, b)
                        imgs.append((ai, bi, sai, sbi))
                        continue
                    sa = a.scales
                    if getattr(spec, "k_tail", False):
                        b = L.pad_k(b)
                        sa = L.pad_k(a).scales
                    if getattr(spec, "m_mask", False) and a.rows % spec.tile_m:
                        sa = np.concatenate([sa, np.zeros((spec.tile_m - a.rows % spec.tile_m, sa.shape[1]),
                                                          dtype=np.uint8)])
                    bi = L.pack_operand(b, key[ki + 8], spec.tile_n)
                    if getattr(spec, "b_wmajor", False):
                        bi = L.wmajor_image(bi, spec.tile_n, b.k // 128, self.mod.wmajor_slices(spec))
                    imgs.append((L.pack_operand(a, key[ki + 7], spec.tile_m), bi,
                                 L.pack_scales_for(sa, spec.atom, key[ki + 9]),
                                 L.pack_scales_for(b.scales, spec.atom, key[ki + 10])))
            with _ph("h2d"):
                out = {}
                for i, nm in enumerate(("a", "b", "sa", "sb")):
                    per = [t.from_numpy(np.ascontiguousarray(imgs[s][i]).view(np.uint8).reshape(-1)) for s in
                           range(n_src)]
                    dev = [x.cuda() for x in per]
                    out[nm] = t.cat([dev[e % n_src] for e in range(self.batch)]) if self.batch > 1 else dev[0]
                out["strides"] = {"stride_a": imgs[0][0].nbytes, "stride_b": imgs[0][1].nbytes,
                                  "stride_sa": imgs[0][2].nbytes, "stride_sb": imgs[0][3].nbytes,
                                  "stride_c": self.m * self.n * 2}
                if ki:
                    out["strides"]["lda"] = lda
            return out

        return state().inputs.get(("img",) + key, make, _tbytes)

    def inputs(self, spec, dist: str, n_src: int, set_idx: int = 0) -> dict:
        n_src = max(1, min(int(n_src), self.batch))  # entry e holds source e mod n_src: only min(n_src, batch) exist
        key = self._key(spec, dist, n_src)
        img = self._image(key, spec, dist, n_src)
        if set_idx == 0:
            bufs = {nm: img[nm] for nm in ("a", "b", "sa", "sb")}
            ptrs = {nm: bufs[nm].data_ptr() for nm in bufs}
        else:
            rot = self.rot
            rep = state().inputs.get(("rot", rot) + key,
                                     lambda: {nm: img[nm].repeat(rot) for nm in ("a", "b", "sa", "sb")}, _tbytes)
            ptrs = {nm: rep[nm].data_ptr() + (set_idx % rot) * img[nm].numel() for nm in rep}
        if self.private_a and self.mod.operand_layout_of(spec, "A") != "mcontig":
            pk = (key, set_idx)
            if pk not in self._priv:
                src = img["a"] if set_idx == 0 else rep["a"][(set_idx % self.rot) * img["a"].numel():
                                                             (set_idx % self.rot + 1) * img["a"].numel()]
                self._priv[pk] = src.clone()
            ptrs["a"] = self._priv[pk].data_ptr()
        ptrs["c"] = self.c
        return {"ptrs": ptrs, "strides": img["strides"]}

    def sk_buffers(self, arm: str, spec) -> dict:
        if arm not in self._sk:
            from kernels.gfx950.mxfp6_gemm import splitk as SK

            t = torch()
            if self.sk and hasattr(self.mod, "sk_workspace"):  # runtime split: the kernel sizes its workspace
                wsb, cb = self.mod.sk_workspace(spec, self.m, self.n, self.k, self.batch, int(self.sk.get("split", 1)))
            else:
                wsb, cb = SK.buffers(spec, self.m, self.n, self.k, self.batch)
            ws = t.empty(max(1, wsb), dtype=t.uint8, device="cuda")
            cnt = t.zeros(max(1, cb), dtype=t.uint8, device="cuda")
            self.own += [ws, cnt]
            self._sk[arm] = {"ws": ws.data_ptr(), "cnt": cnt.data_ptr()}
        return self._sk[arm]

    def run_once(self, fn, grid, block, ka: bytes):
        from builders.gfx950.mxfp6_gemm.libbench import _ph

        with _ph("launch"):
            if self.epi.get("c") == "alias" and self.cin is not None:
                self.ct.copy_(self.cin)  # C = D: the output buffer holds C before the launch
            else:
                self.ct.fill_(-1)  # 0xFFFF: NaN fill
            self.rt.launch(fn, grid, block, ka)
            self.rt.wait_stream(0)
            return self.ct.clone()

    def free(self) -> None:
        self.cin = self.bias = None
        self.own.clear()
        self._priv.clear()
        self._sk.clear()


def same(a, b) -> bool:
    t = torch()
    if isinstance(a, t.Tensor):
        return bool(t.equal(a, b))
    return bool(np.array_equal(a, b))


def host_of(x):
    """Host numpy (uint16) copy of a device output (the host-checked ``order`` sets)."""
    t = torch()
    if isinstance(x, t.Tensor):
        return x.cpu().numpy().view(np.uint16)
    return x


# ------------------------------------------------------------------ persistent per-object verdicts


def _vcache_dir(run: Path) -> Path:
    d = Path(os.environ.get("LIBBENCH_VERIFY_CACHE") or (run / "vcache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def mutants_cached(run: Path, build: str) -> Optional[dict]:
    p = _vcache_dir(run) / f"mut-{build}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except ValueError:
            return None
    return None


def mutants_store(run: Path, build: str, muts: Mapping) -> None:
    p = _vcache_dir(run) / f"mut-{build}.json"
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(muts))
    os.replace(tmp, p)


# ------------------------------------------------------------------ timing


def time_fast(rt, seqs: Mapping[str, Sequence[Callable[[], None]]], timed: Sequence[str], flop: float, man: Mapping,
              clk, rng, screen: bool) -> Dict[str, dict]:
    """Adaptive interleaved batch timing. Returns per arm {"warm": [per-batch {tflops, ms, iters}], "cold": [...],
    "ci_half": relative 95 % CI half-width of the mean batch time, "batches": n, "host_us": host enqueue time per
    launch, "host_bound": bool} plus the SCLK / power of the whole timed span in each warm entry."""
    from builders.gfx950.mxfp6_gemm.libbench import _ph

    budget = float(man.get("fast_budget_ms") or (40.0 if screen else 300.0)) / 1000.0
    target = float(man.get("fast_ci") or 0.005)
    batch_ms = float(man.get("batch_ms") or (1.0 if screen else 2.0))
    min_b = int(man.get("min_batches") or (6 if screen else 12))
    max_b = int(man.get("max_batches") or 400)
    res = {a: {"warm": [], "cold": [], "host_s": 0.0, "launches": 0} for a in timed}
    pos = {a: 0 for a in timed}

    def run(a: str, n: int) -> None:
        s = seqs[a]
        r = len(s)
        i0 = pos[a]
        for i in range(n):
            s[(i0 + i) % r]()
        pos[a] = (i0 + n) % r

    with _ph("warm"):
        # per-launch estimate (after 3 warmup launches): sizes the batches
        nb = {}
        for a in timed:
            run(a, 3)
            rt.wait_stream(0)
            e0, e1 = rt.event(), rt.event()
            e0.record()
            run(a, 5)
            e1.record()
            e1.synchronize()
            est = max(1e-4, e0.elapsed_to(e1) / 5)
            e0.destroy()
            e1.destroy()
            nb[a] = max(1, min(4096, int(round(batch_ms / est))))
        if not screen and clk is not None:
            clk.start()
        t0 = time.perf_counter()
        pending: List[tuple] = []  # (arm, e0, e1, n) of rounds in flight (two rounds deep)

        def drain(keep: int) -> None:
            while len(pending) > keep * len(timed):
                a, e0, e1, n = pending.pop(0)
                e1.synchronize()
                ms = e0.elapsed_to(e1) / n
                e0.destroy()
                e1.destroy()
                res[a]["warm"].append({"tflops": flop / (ms * 1e9), "ms": ms, "iters": n})

        def half(a: str) -> float:
            v = [x["ms"] for x in res[a]["warm"]]
            if len(v) < 2:
                return float("inf")
            mu = sum(v) / len(v)
            sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
            return 1.96 * sd / math.sqrt(len(v)) / mu

        rounds = 0
        while True:
            order = list(timed)
            rng.shuffle(order)
            for a in order:
                e0, e1 = rt.event(), rt.event()
                h0 = time.perf_counter()
                e0.record()
                run(a, nb[a])
                e1.record()
                res[a]["host_s"] += time.perf_counter() - h0
                res[a]["launches"] += nb[a]
                pending.append((a, e0, e1, nb[a]))
            rounds += 1
            drain(1)
            done_n = min(len(res[a]["warm"]) for a in timed)
            if done_n >= min_b and all(half(a) <= target for a in timed):
                break
            if time.perf_counter() - t0 >= budget * len(timed) and done_n >= min(min_b, 3):
                break
            if done_n >= max_b:
                break
        drain(0)
        cs = clk.stop() if (not screen and clk is not None) else {}
    for a in timed:
        w = cs.get("watts_med")
        for x in res[a]["warm"]:
            if w:
                x["mj"] = w * x["ms"]
                x["pj_per_flop"] = w / x["tflops"]
            x.update(cs)
        res[a]["ci_half"] = half(a)
        res[a]["batches"] = len(res[a]["warm"])
        hu = res[a]["host_s"] / max(1, res[a]["launches"]) * 1e6
        med = sorted(x["ms"] for x in res[a]["warm"])[len(res[a]["warm"]) // 2] if res[a]["warm"] else None
        res[a]["host_us"] = hu
        # the host enqueues slower than the GPU runs: the batch time includes launch gaps
        res[a]["host_bound"] = bool(med is not None and hu / 1000.0 > 0.8 * med)
        del res[a]["host_s"], res[a]["launches"]
    # cold-start (post-idle) rounds: confirm stage only
    if not screen:
        with _ph("cold"):
            for _ in range(int(man.get("cold_rounds") if man.get("cold_rounds") is not None else 3)):
                order = list(timed)
                rng.shuffle(order)
                for a in order:
                    rt.wait_stream(0)
                    time.sleep(float(man.get("gap_ms") if man.get("gap_ms") is not None else 25.0) / 1000.0)
                    seqs[a][0]()
                    e0, e1 = rt.event(), rt.event()
                    e0.record()
                    for i in range(3):
                        seqs[a][(i + 1) % len(seqs[a])]()
                    e1.record()
                    e1.synchronize()
                    res[a]["cold"].append(3 * flop / (e0.elapsed_to(e1) * 1e9))
                    e0.destroy()
                    e1.destroy()
    return res
