# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Drop-in call of the 3-D yx Winograd kernels (opt-in; not wired into any default path).

:class:`Winograd3dDropin` turns a :class:`~kernels.conv.conv_winograd3d_select.Winograd3dPlan`
(``mode="dropin"``) for a 3-D conv problem into the launches of one NDHWC-in / NDHWC-out call:

1. one auxiliary launch (``build_yx_aux``): X (FWD) or dY (BWD-data) relayout NDHWC -> c8 into
   a workspace with the zero halo the problem needs (halo form: 0 FWD / 2 BWD-data; adapter
   pad (1,1,1): 1 / 1; pad (0,1,1): z 0 / 2, y x 1), the per-block amax map of the prescale
   (``bps=1``) and the weight transform (flipped for BWD-data), side by side;
2. the main kernel (``build_winograd_yx``), writing Y / dX as NDHWC bf16;
3. with split-K (``ksplit``), the ordered f32 reduction (``build_ks_reduce``).

A FWD plan whose spec sets ``bias`` adds a per-output-channel bias (a contiguous bf16
vector of K, the ``bias=`` argument of the call) in f32 before the output rounding: in the
main kernel's epilogue, or in the split-K reduction (the partials stay raw).

A plan whose spec reads NDHWC directly (``xin="ndhwc"``: the zero halo by predication
(``xpad`` / ``xpad_z``), the prescale in-kernel (``bps=3``)) skips the relayout: its only
auxiliary launch is the weight transform. The fill's 16-byte lane loads then touch one
128-byte line each (TA-bound), so the selector never produces them; they are built from an
explicit spec.

Everything is deterministic (plain stores, ordered split-K reduction). Tensors are torch
tensors on the device (the launcher takes their data pointers); the halo of the c8 workspace
is zeroed once, when the workspace is allocated. Usage::

    plan = select_winograd3d(problem, "fwd", mode="dropin")
    if plan.kind == "yx":
        call = Winograd3dDropin(problem, "fwd", plan)
        y = call(x, w)            # x [D, H, W, C] bf16, w [K, 3, 3, 3, C] bf16 -> [Do, Ho, Wo, K]
        dx = Winograd3dDropin(problem, "dgrad", plan_d)(dy, w)   # dY -> dX, same forward filter
"""

from __future__ import annotations

from typing import Optional

from kernels.conv.conv_bias import conv_bias_signature


class Winograd3dDropin:
    """Built kernels + workspaces of one drop-in yx Winograd call (see the module doc)."""

    def __init__(
        self,
        problem,
        direction: str,
        plan,
        *,
        arch: str = "gfx942",
        device: str = "cuda",
    ):
        import torch

        from kernels.conv import conv_winograd3d as cw
        from kernels.conv import conv_winograd3d_select as sel
        from rocke.helpers import compile_kernel
        from rocke.helpers.spec import SignatureBuilder
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        if plan.kind != "yx" or plan.mode != "dropin":
            raise ValueError(f"needs a yx drop-in plan, got {plan.kind} / {plan.mode}")
        if direction != plan.direction:
            raise ValueError(f"plan is for {plan.direction}, not {direction}")
        if plan.spec_dict.get("bias") and direction != "fwd":
            raise ValueError("drop-in: the conv bias is a forward (FWD) epilogue")
        self.direction = direction
        hz, h = sel._relayout_halos(problem, direction)
        Di, Hi, Wi, C, K = sel._winograd_problem(problem, direction)
        kw = plan.spec_dict
        self.spec = spec = cw.WinogradYxSpec(Di=Di, Hi=Hi, Wi=Wi, C=C, K=K, **kw)
        # the launches below: aux (c8 relayout + weight transform, or the weight transform
        # alone for an NDHWC-direct main kernel -- xin "ndhwc": X / dY read in place, the
        # zero halo by predication, the prescale in-kernel, bps=3), main (X, U, Y[, E]),
        # split-K reduction; anything else is refused before any allocation
        why = cw.dropin_spec_error(spec, hz, h, ndhwc_ok=True)
        if why:
            raise ValueError(f"drop-in: {why}")
        self.bps = spec.bps
        self.ndhwc = spec.xin == "ndhwc"
        # source (unpadded) dims of the relayout, the main kernel's output dims, the
        # forward filter [K, 3, 3, 3, C] of the problem (both directions)
        self.src = (Di - 2 * hz, Hi - 2 * h, Wi - 2 * h, C)
        self.out = (spec.Do, spec.Ho, spec.Wo, K)
        self.wshape = (problem.K, 3, 3, 3, problem.C)
        halo = h if hz == h else (hz, h, h)
        odt = "f16" if spec.op_dtype == "f16" else "bf16"
        wtv = plan.wtv or 1
        wt3 = (
            wtv in (3, 4)
            and odt == "f16"
            and spec.stage == "lds16"
            and not spec.b16
            and not spec.bc
        )
        dgrad = direction == "dgrad"
        if self.ndhwc:
            if wt3:
                ka = cw.build_yx_weight_transform_v3(
                    cw.YxWeightTransformV3Spec(
                        K, C, flip=dgrad, swz=wtv == 4, my=spec.my
                    )
                )
                ga = cw.yx_weight_transform_v3_grid(K, C)
            else:
                ka = cw.build_yx_weight_transform(
                    cw.YxWeightTransformSpec(
                        K,
                        C,
                        out_dtype=odt,
                        fold=spec.stage in ("reg", "wlds"),
                        u16=spec.b16,
                        uc=spec.bc,
                        flip=dgrad,
                    )
                )
                ga = cw.yx_weight_transform_grid(K, C)
            sga = SignatureBuilder().ptr("W", "bf16").ptr("U", odt)
            self._caux = LaunchConfig(grid=ga, block=(256, 1, 1))
        else:
            ka = cw.build_yx_aux(
                cw.YxAuxSpec(
                    *self.src,
                    K,
                    out_dtype=odt,
                    fold=spec.stage in ("reg", "wlds"),
                    rev=spec.xrev,
                    halo=halo,
                    flip=dgrad,
                    wtv=(wtv if wt3 else 1),
                    amax=self.bps == 1,
                    my=spec.my,
                )
            )
            sga = (
                SignatureBuilder()
                .ptr("X", "bf16")
                .ptr("X8", "bf16")
                .ptr("W", "bf16")
                .ptr("U", odt)
            )
            if self.bps == 1:
                sga = sga.ptr("E", "i32")
            self._caux = LaunchConfig(
                grid=cw.yx_aux_grid(*self.src, K, wtv=(wtv if wt3 else 1)),
                block=(256, 1, 1),
            )
        self._aux = KernelLauncher(
            hsaco=compile_kernel(ka, arch=arch).hsaco,
            kernel_name=ka.name,
            signature=sga.build(),
        )
        km = cw.build_winograd_yx(spec)
        names = [p.name for p in km.params]
        self.bias = spec.bias
        main_bias = spec.bias and spec.ksplit == 1
        want = (
            ["X", "U", "Y"]
            + (["E"] if self.bps in (1, 2) else [])
            + (["Bias", "Bias_bytes", "Act_lo", "Act_hi"] if main_bias else [])
        )
        if names != want:
            raise ValueError(f"drop-in: main kernel arguments {names}, not {want}")
        self.ks = spec.ksplit
        sgm = (
            SignatureBuilder()
            .ptr("X", "bf16")
            .ptr("U", odt)
            .ptr("Y", "f32" if self.ks > 1 else "bf16")
        )
        if self.bps in (1, 2):
            sgm = sgm.ptr("E", "i32")
        if main_bias:
            sgm = conv_bias_signature(sgm, "bf16")
        self._main = KernelLauncher(
            hsaco=compile_kernel(km, arch=arch).hsaco,
            kernel_name=km.name,
            signature=sgm.build(),
        )
        self._cmain = LaunchConfig(
            grid=cw.winograd_yx_grid(spec), block=(spec.block_size, 1, 1)
        )
        self.kernel_names = [ka.name, km.name]
        nel = spec.Do * spec.Ho * spec.Wo * K
        if self.ks > 1:
            kr = cw.build_ks_reduce(cw.KsReduceSpec(nel, self.ks, K, bias=spec.bias))
            sgr = SignatureBuilder().ptr("P", "f32").ptr("Y", "bf16")
            if spec.bias:
                sgr = conv_bias_signature(sgr, "bf16")
            self._red = KernelLauncher(
                hsaco=compile_kernel(kr, arch=arch).hsaco,
                kernel_name=kr.name,
                signature=sgr.build(),
            )
            self._cred = LaunchConfig(grid=cw.ks_reduce_grid(nel), block=(256, 1, 1))
            self.kernel_names.append(kr.name)
        # workspaces: c8 input with a zero halo (zeroed once; the relayout writes the interior),
        # transformed weights, amax map, split-K partials
        self.X8 = (
            None
            if self.ndhwc
            else torch.zeros(C // 8, Di, Hi, Wi, 8, device=device, dtype=torch.bfloat16)
        )
        udt = torch.float16 if odt == "f16" else torch.bfloat16
        self.U = torch.empty(3 * spec.nbp * 4 * C * K, device=device, dtype=udt)
        self.E = (
            torch.zeros(
                cw.x_to_c8_lds_grid(*self.src)[0], device=device, dtype=torch.int32
            )
            if self.bps == 1
            else None
        )
        self.P = (
            torch.empty(self.ks * nel, device=device, dtype=torch.float32)
            if self.ks > 1
            else None
        )

    def __call__(
        self,
        x,
        w,
        y: Optional[object] = None,
        bias: Optional[object] = None,
        act_lo: float = float("-inf"),
        act_hi: float = float("inf"),
    ):
        """x: [D, H, W, C] (or [1, D, H, W, C]) bf16 -- X for FWD, dY for BWD-data; w: the
        forward filter [K, 3, 3, 3, C] bf16 (both directions); y: optional output
        [Do, Ho, Wo, K] bf16 (Y / dX), allocated when None; bias: the [K] bf16 bias of a
        plan built with it (and only then), its fp32 sum clamped to [act_lo, act_hi].
        Returns y."""
        import torch

        # the kernels' buffer ranges come from the problem, not from the tensors: refuse
        # any tensor that is not exactly the one they address (shape, dtype, layout,
        # the workspaces' device)
        x = x.reshape(self.src) if x.dim() == 5 else x
        if (bias is not None) != self.bias:
            raise ValueError(
                "bias: the plan "
                + ("adds a bias, pass it" if self.bias else "has no bias epilogue")
            )
        for nm, t, shape in (
            (("x", x, self.src), ("w", w, self.wshape))
            + ((("y", y, self.out),) if y is not None else ())
            + ((("bias", bias, self.out[3:]),) if bias is not None else ())
        ):
            if (
                tuple(t.shape) != shape
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device != self.U.device
            ):
                raise ValueError(
                    f"{nm}: contiguous bf16 {shape} on {self.U.device}, got "
                    f"{tuple(t.shape)} {t.dtype} {t.device}"
                    f"{'' if t.is_contiguous() else ' (strided)'}"
                )
        if y is None:
            y = torch.empty(self.out, device=x.device, dtype=torch.bfloat16)
        ea = {"E": self.E} if self.bps == 1 else {}
        if self.ndhwc:
            self._aux({"W": w, "U": self.U}, config=self._caux)
        else:
            self._aux(
                {"X": x, "X8": self.X8, "W": w, "U": self.U, **ea}, config=self._caux
            )
        xin = x if self.ndhwc else self.X8
        eb = (
            {
                "Bias": bias,
                "Bias_bytes": bias.nbytes,
                "Act_lo": float(act_lo),
                "Act_hi": float(act_hi),
            }
            if bias is not None
            else {}
        )
        if self.ks > 1:
            self._main({"X": xin, "U": self.U, "Y": self.P, **ea}, config=self._cmain)
            self._red({"P": self.P, "Y": y, **eb}, config=self._cred)
        else:
            self._main({"X": xin, "U": self.U, "Y": y, **ea, **eb}, config=self._cmain)
        return y
