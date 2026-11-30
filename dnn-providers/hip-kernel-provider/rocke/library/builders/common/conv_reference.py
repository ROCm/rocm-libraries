# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reference convolutions for verify paths.

Five forward/backward implementations are provided:

* ``conv_reference``         — torch-based (``F.conv2d`` / ``F.conv3d``), works
  on any GPU target.
* ``conv_reference_gfx1250`` — hand-written numpy reference for gfx1250.
  Accumulates in float32 with no GPU driver dependency.  Only supports 2-D
  NHWC forward convolution.
* ``dgrad_reference``        — torch-based backward-data reference via
  ``torch.nn.grad.conv2d_input``.
* ``dgrad_reference_gfx1250`` — hand-written numpy reference for gfx1250.
  Accumulates in float32 with no GPU driver dependency.  Only supports 2-D
  NHWK/KYXC → NHWC dgrad convolution.
* ``wgrad_reference_gfx1250`` — hand-written numpy reference for gfx1250.
  Accumulates in float32 with no GPU driver dependency.  Only supports 2-D
  NHWC/NHWK → KYXC wgrad convolution.
"""

from __future__ import annotations

import contextlib
import functools

import torch
import torch.nn.functional as F

# torch's GPU convolutions mis-compute an fp32 operand larger than 2^32 bytes:
# the batch images past that offset come back wrong (measured with MIOpen on a
# 4.8 GB fp32 activation). The forward and backward-data references therefore
# run batch slices whose fp32 operands stay below a 2^31-byte cap -- well under
# the 2^32 break point, so a slice can never straddle it -- and concatenate
# them; every image is independent in those two directions.
_MAX_SLICE_BYTES = 2**31 - 1


def _out_extent(i: int, f: int, s: int, pad: int, d: int) -> int:
    return (i + 2 * pad - d * (f - 1) - 1) // s + 1


def _image_elems(p) -> int:
    """Elements of one image's input or output activation, whichever is larger."""
    out = (
        _out_extent(p.Hi, p.Y, p.sH, p.pH, p.dH)
        * _out_extent(p.Wi, p.X, p.sW, p.pW, p.dW)
        * p.K
    )
    inp = p.Hi * p.Wi * p.C
    if p.is_3d:
        out *= _out_extent(p.Di, p.Z, p.sD, p.pD, p.dD)
        inp *= p.Di
    return max(out, inp)


def _batch_slices(p, n: int):
    """``[(n0, count), ...]`` covering a batch of ``n`` in fp32-safe slices."""
    step = max(1, _MAX_SLICE_BYTES // (4 * _image_elems(p)))
    return [(n0, min(step, n - n0)) for n0 in range(0, n, step)]


@contextlib.contextmanager
def ieee_fp32():
    """Run torch's fp32 convolutions in IEEE fp32, never TF32.

    The references below are the fp32 truth a TF32 kernel is judged against,
    and torch >= 2.9 defaults ``torch.backends.cudnn.conv.fp32_precision`` to
    ``"tf32"`` (``allow_tf32=True`` before that): once the backend honours it,
    the reference itself would silently become TF32. The new per-operator API
    is used where it exists, for the GPU (cuDNN / MIOpen) and the CPU (oneDNN)
    convolutions alike -- mixing it with the legacy ``allow_tf32`` flag makes
    torch raise -- and the previous settings are restored on exit.
    """
    cudnn = torch.backends.cudnn
    convs = [
        conv
        for conv in (
            getattr(cudnn, "conv", None),
            getattr(getattr(torch.backends, "mkldnn", None), "conv", None),
        )
        if conv is not None and hasattr(conv, "fp32_precision")
    ]
    if convs:
        old = [conv.fp32_precision for conv in convs]
        for conv in convs:
            conv.fp32_precision = "ieee"
        try:
            yield
        finally:
            for conv, prec in zip(convs, old):
                conv.fp32_precision = prec
    else:
        old = cudnn.allow_tf32
        cudnn.allow_tf32 = False
        try:
            yield
        finally:
            cudnn.allow_tf32 = old


# A TF32 kernel's error, peak-relative, against :func:`tf32_reference_inputs`:
# gfx950's BF16x3 emulation is about fp32 accurate, and 1e-4 fails a single
# bf16 pass or a dropped cross term. gfx942's native XF32 is judged on masked
# inputs, which leaves only accumulation error, held to 1e-3.
TF32_REFERENCE_TOL = {"emulated": 1e-4, "native": 1e-3}


def _tf32_native(arch: str) -> bool:
    from kernels.conv.direct_aot_jobs import tf32_is_emulated

    return not tf32_is_emulated(arch)


def tf32_reference_inputs(t: torch.Tensor, arch: str, dtype: str = "tf32"):
    """``t`` as the MMA on ``arch`` consumes it for a ``dtype`` problem.

    A native XF32 MFMA (gfx942) reads the top 19 bits of each fp32 operand
    (``& 0xFFFFE000``); the BF16x3 emulation (gfx950) and the fp32 atoms use
    the full payload, so every other case returns ``t`` unchanged. The arch
    question is the catalog's (``tf32_is_emulated``).
    """
    if dtype != "tf32" or not _tf32_native(arch):
        return t
    return (t.view(torch.int32) & -0x2000).view(torch.float32)


def tf32_reference_tol(arch: str) -> float:
    """The TF32 bound for ``arch`` against :func:`tf32_reference_inputs`."""
    return TF32_REFERENCE_TOL["native" if _tf32_native(arch) else "emulated"]


def _ieee(fn):
    """Decorate a torch reference to run under :func:`ieee_fp32`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with ieee_fp32():
            return fn(*args, **kwargs)

    return wrapper


@_ieee
def wgrad_reference(X: torch.Tensor, dY: torch.Tensor, p) -> torch.Tensor:
    """Compute a float32 reference weight gradient for a convolution problem.

    Uses ``torch.nn.grad.conv2d_weight`` / ``conv3d_weight`` so the result is
    numerically identical to what autograd would produce.  The output layout
    matches the wgrad kernel convention: KYXC for 2-D, KZYXC for 3-D.

    Args:
        X:  Input activations, shape (N, H, W, C) or (N, D, H, W, C), any dtype.
        dY: Output gradient, shape (N, Ho, Wo, K) or (N, Do, Ho, Wo, K), any dtype.
        p:  ConvProblem carrying stride/padding/dilation/groups.

    Returns:
        Weight gradient as a float32 torch.Tensor in KYXC / KZYXC layout.
    """
    if not p.is_3d:
        X_t = X.float().cuda().permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
        dY_t = dY.float().cuda().permute(0, 3, 1, 2).contiguous()  # NHWK -> NKHW
        dW_nchw = torch.nn.grad.conv2d_weight(
            X_t,
            weight_size=(p.K, p.C // p.groups, p.Y, p.X),
            grad_output=dY_t,
            stride=(p.sH, p.sW),
            padding=(p.pH, p.pW),
            dilation=(p.dH, p.dW),
            groups=p.groups,
        )
        # KCHW -> KHWC (KYXC)
        return dW_nchw.permute(0, 2, 3, 1).contiguous()
    else:
        X_t = X.float().cuda().permute(0, 4, 1, 2, 3).contiguous()  # NDHWC -> NCDHW
        dY_t = dY.float().cuda().permute(0, 4, 1, 2, 3).contiguous()  # NDHWK -> NKDHW
        dW_ncdhw = torch.nn.grad.conv3d_weight(
            X_t,
            weight_size=(p.K, p.C // p.groups, p.Z, p.Y, p.X),
            grad_output=dY_t,
            stride=(p.sD, p.sH, p.sW),
            padding=(p.pD, p.pH, p.pW),
            dilation=(p.dD, p.dH, p.dW),
            groups=p.groups,
        )
        # KCDHW -> KDHWC (KZYXC)
        return dW_ncdhw.permute(0, 2, 3, 4, 1).contiguous()


def _sawtooth_cycle_sum(n: int, period: int) -> float:
    """``sum_{i=0}^{n-1} ((i % period) - (period-1)/2)`` in closed form.

    A full period's terms are ``0, 1, ..., period-1`` shifted to be zero-mean
    (``(period-1)/2`` is their exact mean), so each complete cycle sums to
    exactly ``0`` regardless of ``period``'s parity; only the trailing partial
    cycle (``n % period`` terms) contributes. This keeps the sum's magnitude
    bounded by ``O(period**2)`` no matter how large ``n`` is -- the point,
    since ``n`` here is ``N`` and can genuinely overflow i32 byte addressing.
    """
    rem = n % period
    return rem * (rem - 1) / 2.0 - rem * (period - 1) / 2.0


def _sawtooth_value(v: int, period: int) -> float:
    """Zero-mean-over-a-period value ``(v % period) - (period-1)/2``."""
    return (v % period) - (period - 1) / 2.0


def wgrad_ramp_reference(p, period: int = 17) -> list:
    """Expected ``dW[:, y, x, :]`` under the "sawtooth" pattern, with no torch
    call and no full-tensor reference computation.

    Pair with :func:`wgrad_ramp_operands`: ``X[n]`` is a zero-mean sawtooth of
    ``n`` (:func:`_sawtooth_value`, summed in closed form via
    :func:`_sawtooth_cycle_sum`) broadcast over every channel/spatial
    position, and ``dY[ho, wo]`` is ``1`` plus a zero-mean sawtooth of ``ho``
    and of ``wo``, broadcast over every image/output-channel. Summing ``X``
    over the full ``N`` reduction collapses to one closed-form sum
    independent of how large ``N`` is -- a cheap, dependency-free check that
    the addr64 K-loop's per-iteration ``(n0, ho0, wo0)`` tile-origin decode is
    sound at genuinely overflowing ``N``, independent of whatever
    ``torch.nn.grad.conv2d_weight`` does at that scale (it has been observed
    to be wrong at large channel counts). ``dY``'s ``(ho, wo)`` term is what
    makes this sensitive to the *in-image* half of that decode too: a pattern
    constant across ``(ho, wo)`` would give the same expected sum whether the
    tile origin's ``ho0``/``wo0`` decoded correctly or not, as long as ``n0``
    was right.

    The sawtooth's zero mean (:func:`_sawtooth_cycle_sum`) keeps ``X``'s
    contribution bounded by ``O(period**2)`` regardless of ``N`` -- unlike a
    plain ``n % period`` ramp, whose sum grows with ``N`` and overflows a
    fp16 output at the ``N`` this check targets; ``dY``'s position term is
    bounded by ``O(period) * Ho * Wo`` regardless of ``N`` for the same
    reason (it is never summed over ``N``). ``period`` must stay small enough
    that ``(period-1)/2`` (a half-integer) and both bounded sums stay exact
    in fp16 -- 17 (odd, so it cannot alias with any even tile/stride extent)
    keeps every magnitude well under fp16's 2**11 exact-integer range even
    for large ``Ho*Wo``.

    Returns a ``(Y, X)`` nested list of the expected float value per tap.
    """
    n_sum = _sawtooth_cycle_sum(p.N, period)

    def _valid(out_extent, stride, pad, dil, in_extent, tap):
        count = 0
        pos_sum = 0.0
        for o in range(out_extent):
            coord = o * stride - pad + tap * dil
            if 0 <= coord < in_extent:
                count += 1
                pos_sum += _sawtooth_value(o, period)
        return count, pos_sum

    expected = []
    for y in range(p.Y):
        n_ho, pos_ho_sum = _valid(p.Ho, p.sH, p.pH, p.dH, p.Hi, y)
        row = []
        for x in range(p.X):
            n_wo, pos_wo_sum = _valid(p.Wo, p.sW, p.pW, p.dW, p.Wi, x)
            total = n_sum * (n_ho * n_wo + pos_ho_sum * n_wo + n_ho * pos_wo_sum)
            row.append(float(total))
        expected.append(row)
    return expected


def wgrad_ramp_operands(p, torch_dtype=None, period: int = 17):
    """``(dY, X)`` for :func:`wgrad_ramp_reference`'s pattern.

    ``dY`` is ``NHWK``, value ``1 + sawtooth(ho) + sawtooth(wo)`` broadcast
    over ``(N, K)`` -- the position term is what lets a wrong K-tile-origin
    ``ho0``/``wo0`` decode change the expected sum, not just a wrong ``n0``.
    ``X`` is ``NHWC``, a zero-mean sawtooth of ``n`` broadcast over
    ``(Hi, Wi, C)``. Shapes/layout match ``wgrad_reference``'s inputs, and
    the return order matches the wgrad ABI's ``(A, B) = (dY, X)`` binding.
    """
    kw = {} if torch_dtype is None else {"dtype": torch_dtype}
    n_vals = (torch.arange(p.N, dtype=torch.float32) % period) - (period - 1) / 2.0
    X = (
        n_vals.view(p.N, 1, 1, 1)
        .expand(p.N, p.Hi, p.Wi, p.C)
        .to(**kw)
        .contiguous()
    )
    ho_vals = (torch.arange(p.Ho, dtype=torch.float32) % period) - (period - 1) / 2.0
    wo_vals = (torch.arange(p.Wo, dtype=torch.float32) % period) - (period - 1) / 2.0
    dY_pos = 1.0 + ho_vals.view(1, p.Ho, 1, 1) + wo_vals.view(1, 1, p.Wo, 1)
    dY = dY_pos.expand(p.N, p.Ho, p.Wo, p.K).to(**kw).contiguous()
    return dY, X


def wgrad_ramp_reference_tensor(p, period: int = 17) -> torch.Tensor:
    """Full ``(K, Y, X, Cg)`` reference for the sawtooth pattern.

    Broadcasts :func:`wgrad_ramp_reference`'s per-tap closed form over every
    ``(k, c)``, so it plugs directly into the standard peak-normalised verify
    path (``_verify_kernel`` in ``benchmark_implicit_gemm_conv.py``) with no
    changes to that path.
    """
    expected = wgrad_ramp_reference(p, period=period)
    Cg = p.C // p.groups
    out = torch.empty((p.K, p.Y, p.X, Cg), dtype=torch.float32)
    for y in range(p.Y):
        for x in range(p.X):
            out[:, y, x, :] = expected[y][x]
    return out


def wgrad_ramp_check(
    dW: torch.Tensor, p, period: int = 17, tol: float = 1e-2
) -> tuple:
    """Compare a ``KYXC`` wgrad output against :func:`wgrad_ramp_reference`.

    Uses the same peak-normalised metric as the benchmark's verify path
    (``max|out-ref| / max(|ref|, 1)``), computed per ``(y, x)`` tap over the
    full ``(K, Cg)`` slice (cheap: ``dW`` is bounded by ``K*C*Y*X``,
    independent of the overflowing ``N``).

    Returns ``(passed, rel_err)``.
    """
    expected = wgrad_ramp_reference(p, period=period)
    rel_err = 0.0
    dW_f = dW.float()
    for y in range(p.Y):
        for x in range(p.X):
            exp = expected[y][x]
            diff = (dW_f[:, y, x, :] - exp).abs().max().item()
            rel_err = max(rel_err, diff / max(abs(exp), 1.0))
    return rel_err < tol, rel_err


@_ieee
def dgrad_reference(dY: torch.Tensor, W: torch.Tensor, p) -> torch.Tensor:
    """Compute a float32 reference input gradient for a convolution problem.

    Uses ``torch.nn.grad.conv2d_input`` so the result is numerically identical
    to what autograd would produce.  The output layout matches the dgrad kernel
    convention: NHWC for 2-D.

    Args:
        dY: Output gradient, shape (N, Ho, Wo, K), any dtype.
        W:  Weight tensor, shape (K, Y, X, C), any dtype.
        p:  ConvProblem carrying stride/padding/dilation/groups.

    Returns:
        Input gradient as a float32 torch.Tensor in NHWC layout.
    """
    slices = _batch_slices(p, dY.shape[0])
    if len(slices) > 1:
        return torch.cat([dgrad_reference(dY[n0 : n0 + n], W, p) for n0, n in slices])
    dY_t = dY.float().cuda().permute(0, 3, 1, 2).contiguous()  # NHWK -> NKHW
    W_t = W.float().cuda().permute(0, 3, 1, 2).contiguous()  # KYXC -> KCYX
    dX_nchw = torch.nn.grad.conv2d_input(
        input_size=(dY.shape[0], p.C, p.Hi, p.Wi),
        weight=W_t,
        grad_output=dY_t,
        stride=(p.sH, p.sW),
        padding=(p.pH, p.pW),
        dilation=(p.dH, p.dW),
        groups=p.groups,
    )
    return dX_nchw.permute(0, 2, 3, 1).contiguous()  # NCHW -> NHWC


@_ieee
def conv_reference(
    A: torch.Tensor, B: torch.Tensor, p, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Compute a reference output for a forward convolution problem.

    Both 2-D (NHWC input, KHWC weight) and 3-D (NDHWC input, KDHWC weight)
    problems are supported.  The computation is always done in float32.
    The output layout matches the kernel convention: NHWC for 2-D, NDHWC for 3-D.

    Args:
        A: Input tensor, shape (N, H, W, C) or (N, D, H, W, C), any dtype.
        B: Weight tensor, shape (K, Y, X, C) or (K, Z, Y, X, C), any dtype.
        p: ConvProblem instance carrying stride/padding/dilation/groups.
        out_dtype: If given, the fp32 result is cast to this dtype then back to
            float32.  This simulates the kernel's output rounding so that the
            reference matches the precision the kernel can actually achieve.

    Returns:
        Reference output as a float32 torch.Tensor.
    """
    # The backend's conv produces garbage once an fp32 operand passes 2**31
    # bytes (seen on an 8x768x768x256 batch: the last image is wrong). The
    # batch slices keep each call under that; an image past it on its own
    # cannot be split, so it is refused instead of verified against garbage.
    img_bytes = 4 * _image_elems(p)
    if img_bytes > _MAX_SLICE_BYTES:
        raise ValueError(
            f"conv_reference: one {p.Hi}x{p.Wi}x{p.C} image needs "
            f"{img_bytes} fp32 bytes, past the backend's 2**31 limit; "
            "the batch split cannot make it fit"
        )
    slices = _batch_slices(p, A.shape[0])
    if len(slices) > 1:
        return torch.cat(
            [conv_reference(A[n0 : n0 + n], B, p, out_dtype) for n0, n in slices]
        )
    if not p.is_3d:
        # B layout is KYXC with C = C_total. PyTorch F.conv2d expects weights
        # shaped [K, C/groups, Y, X]. Each filter stores cpg channels contiguously
        # at the start of its C dimension; slice to cpg then permute.
        Cg = p.C // p.groups
        B_t = (
            B.float().cuda()[:, :, :, :Cg].permute(0, 3, 1, 2)
        )  # [K,Y,X,Cg]->[K,Cg,Y,X]
        A_t = A.float().cuda().permute(0, 3, 1, 2)  # NHWC -> NCHW
        result = (
            F.conv2d(
                A_t,
                B_t,
                stride=(p.sH, p.sW),
                padding=(p.pH, p.pW),
                dilation=(p.dH, p.dW),
                groups=p.groups,
            )
            .permute(0, 2, 3, 1)  # NCHW -> NHWC
            .contiguous()
        )
    else:
        A_t = A.float().cuda().permute(0, 4, 1, 2, 3)  # NDHWC -> NCDHW
        Cg = p.C // p.groups
        B_t = (
            B.float().cuda()[:, :, :, :, :Cg].permute(0, 4, 1, 2, 3)
        )  # [K,Z,Y,X,Cg]->[K,Cg,Z,Y,X]
        result = (
            F.conv3d(
                A_t,
                B_t,
                stride=(p.sD, p.sH, p.sW),
                padding=(p.pD, p.pH, p.pW),
                dilation=(p.dD, p.dH, p.dW),
                groups=p.groups,
            )
            .permute(0, 2, 3, 4, 1)  # NCDHW -> NDHWC
            .contiguous()
        )
    if out_dtype is not None:
        result = result.to(out_dtype).float()
    return result


def conv_reference_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    p,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Hand-written float32 reference for 2-D NHWC forward convolution.

    Implements the convolution directly in numpy so there is no dependency on
    torch.nn or any GPU driver.  Accumulation is always in float32 to keep
    the reference numerically clean even for large filter footprints.

    Supports grouped convolution (``p.groups > 1``) and arbitrary
    stride / padding / dilation.  3-D problems are not supported; call
    ``conv_reference`` instead.

    Args:
        A: Input tensor, shape ``(N, Hi, Wi, C)``, any dtype.
        B: Weight tensor, shape ``(K, Y, X, C)``, any dtype.
        p: ``ConvProblem`` instance (carries stride / padding / dilation /
           groups).
        out_dtype: If given, the fp32 result is cast to this dtype then back to
            float32.  This simulates the kernel's output rounding so that the
            reference matches the precision the kernel can actually achieve.

    Returns:
        Float32 torch.Tensor of shape ``(N, Ho, Wo, K)`` on CPU.
    """
    import numpy as np

    A_np = A.float().cpu().numpy()  # (N, Hi, Wi, C)
    B_np = B.float().cpu().numpy()  # (K, Y, X, C)

    N, Hi, Wi, C = A_np.shape
    K = B_np.shape[0]
    Ho, Wo = p.Ho, p.Wo
    g = p.groups
    Cg = C // g  # input channels per group
    Kg = K // g  # output channels per group

    out = np.zeros((N, Ho, Wo, K), dtype=np.float32)

    for grp in range(g):
        a_grp = A_np[:, :, :, grp * Cg : (grp + 1) * Cg]  # (N, Hi, Wi, Cg)
        b_grp = B_np[grp * Kg : (grp + 1) * Kg]  # (Kg, Y, X, Cg)
        for n in range(N):
            for ho in range(Ho):
                for wo in range(Wo):
                    for y in range(p.Y):
                        hi = ho * p.sH - p.pH + y * p.dH
                        if hi < 0 or hi >= Hi:
                            continue
                        for x in range(p.X):
                            wi = wo * p.sW - p.pW + x * p.dW
                            if wi < 0 or wi >= Wi:
                                continue
                            # a_vec: (Cg,)  b_slice: (Kg, Cg)
                            a_vec = a_grp[n, hi, wi, :].astype(np.float32)
                            b_slice = b_grp[:, y, x, :].astype(np.float32)
                            out[n, ho, wo, grp * Kg : (grp + 1) * Kg] += b_slice @ a_vec

    result = torch.from_numpy(out.astype(np.float32))
    if out_dtype is not None:
        result = result.to(out_dtype).float()
    return result


def dgrad_reference_gfx1250(
    dY: torch.Tensor,
    W: torch.Tensor,
    p,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Hand-written float32 reference for 2-D NHWK dgrad convolution.

    Implements the input-gradient computation directly in numpy so there is no
    dependency on torch.nn or any GPU driver.  Accumulation is always in float32.

    Supports grouped convolution (``p.groups > 1``) and arbitrary
    stride / padding / dilation.  3-D problems are not supported; call
    ``dgrad_reference`` instead.

    Args:
        dY: Output gradient, shape ``(N, Ho, Wo, K)``, any dtype.
        W:  Weight tensor, shape ``(K, Y, X, C)``, any dtype.
        p:  ``ConvProblem`` instance (carries stride / padding / dilation /
            groups, Hi, Wi).
        out_dtype: If given, the fp32 result is cast to this dtype then back to
            float32.

    Returns:
        Float32 torch.Tensor of shape ``(N, Hi, Wi, C)`` on CPU.
    """
    import numpy as np

    dY_np = dY.float().cpu().numpy()  # (N, Ho, Wo, K)
    W_np = W.float().cpu().numpy()  # (K, Y, X, C)

    N, Ho, Wo, K = dY_np.shape
    Hi, Wi = p.Hi, p.Wi
    g = p.groups
    C = p.C
    Cg = C // g  # input channels per group
    Kg = K // g  # output channels per group
    if W_np.shape[3] != Cg:
        raise ValueError(
            f"expected W last dim Cg={Cg} (=C/groups), got {W_np.shape[3]}"
        )

    dX = np.zeros((N, Hi, Wi, C), dtype=np.float32)
    for grp in range(g):
        w_grp = W_np[grp * Kg : (grp + 1) * Kg]  # (Kg, Y, X, Cg)
        for n in range(N):
            for ho in range(Ho):
                for wo in range(Wo):
                    dy_vec = dY_np[n, ho, wo, grp * Kg : (grp + 1) * Kg].astype(
                        np.float32
                    )  # (Kg,)
                    for y in range(p.Y):
                        hi = ho * p.sH - p.pH + y * p.dH
                        if hi < 0 or hi >= Hi:
                            continue
                        for x in range(p.X):
                            wi = wo * p.sW - p.pW + x * p.dW
                            if wi < 0 or wi >= Wi:
                                continue
                            # w_grp[:, y, x, :] shape: (Kg, Cg)
                            # dy_vec @ w_grp[:, y, x, :] -> (Cg,)
                            dX[n, hi, wi, grp * Cg : (grp + 1) * Cg] += dy_vec @ w_grp[
                                :, y, x, :
                            ].astype(np.float32)

    result = torch.from_numpy(dX)
    if out_dtype is not None:
        result = result.to(out_dtype).float()
    return result


def wgrad_reference_gfx1250(
    X: torch.Tensor,
    dY: torch.Tensor,
    p,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Hand-written float32 reference for 2-D KYXC wgrad convolution.

    Implements the weight-gradient computation directly in numpy so there is no
    dependency on torch.nn or any GPU driver.  Accumulation is always in float32.

    Supports grouped convolution (``p.groups > 1``) and arbitrary
    stride / padding / dilation.  3-D problems are not supported; call
    ``wgrad_reference`` instead.

    Args:
        X:  Input activations, shape ``(N, Hi, Wi, C)``, any dtype.
        dY: Output gradient, shape ``(N, Ho, Wo, K)``, any dtype.
        p:  ``ConvProblem`` instance (carries stride / padding / dilation /
            groups).
        out_dtype: If given, the fp32 result is cast to this dtype then back to
            float32.

    Returns:
        Float32 torch.Tensor of shape ``(K, Y, X, Cg)`` on CPU, where
        ``Cg = C // groups`` (per-group input channels).
    """
    import numpy as np

    X_np = X.float().cpu().numpy()  # (N, Hi, Wi, C)
    dY_np = dY.float().cpu().numpy()  # (N, Ho, Wo, K)

    N, Hi, Wi, C = X_np.shape
    _, Ho, Wo, K = dY_np.shape
    g = p.groups
    Cg = C // g  # input channels per group
    Kg = K // g  # output channels per group

    dW = np.zeros((K, p.Y, p.X, Cg), dtype=np.float32)
    for grp in range(g):
        x_grp = X_np[:, :, :, grp * Cg : (grp + 1) * Cg]  # (N, Hi, Wi, Cg)
        for n in range(N):
            for ho in range(Ho):
                for wo in range(Wo):
                    dy_vec = dY_np[n, ho, wo, grp * Kg : (grp + 1) * Kg].astype(
                        np.float32
                    )  # (Kg,)
                    for y in range(p.Y):
                        hi = ho * p.sH - p.pH + y * p.dH
                        if hi < 0 or hi >= Hi:
                            continue
                        for x in range(p.X):
                            wi = wo * p.sW - p.pW + x * p.dW
                            if wi < 0 or wi >= Wi:
                                continue
                            x_vec = x_grp[n, hi, wi, :].astype(np.float32)  # (Cg,)
                            # outer product: (Kg,1) * (1,Cg) -> (Kg, Cg)
                            dW[
                                grp * Kg : (grp + 1) * Kg,
                                y,
                                x,
                                :,
                            ] += (
                                dy_vec[:, None] * x_vec[None, :]
                            )

    result = torch.from_numpy(dW)
    if out_dtype is not None:
        result = result.to(out_dtype).float()
    return result
