# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Two-launch (reduce + apply) runner for the dynamic split batchnorm2d candidates.

Shared by the AOT benchmark and the validators so the workspace, kernarg and
grid conventions live in one place.
"""

from __future__ import annotations

from typing import Any

from rocke.instances.common.batchnorm2d import (
    batchnorm2d_split_dyn_grid,
    batchnorm2d_split_dyn_workspace_floats,
)
from rocke.runtime.launcher import KernelLauncher, LaunchConfig


def fwd_stat_values(bufs) -> dict:
    """Statistic pointers of a training forward launch.

    ``rm`` / ``rv`` are the running statistics read (In); the written (Out)
    buffers are ``rm_out`` / ``rv_out`` and default to the In buffers (the
    aliased, in-place case). Without ``rm`` the running update is off (null
    pointers); without ``mean`` / ``invstd`` the saved statistics are off.
    """
    p = lambda k: bufs[k].data_ptr() if k in bufs else 0  # noqa: E731
    return {
        "RunningMeanIn": p("rm"),
        "RunningVarIn": p("rv"),
        "RunningMeanOut": p("rm_out") or p("rm"),
        "RunningVarOut": p("rv_out") or p("rv"),
        "SavedMean": p("mean"),
        "SavedInvStd": p("invstd"),
    }


def infer_stat_values(bufs, stat_form: str = "var_eps", eps: float = 1e-5) -> dict:
    """Statistic arguments of an inference launch (``rm`` = mean, ``rv`` = variance
    for ``var_eps`` or inverse standard deviation for ``inv_var``). Every inference
    kernel takes both ``eps`` and the runtime ``inv_var`` flag."""
    from rocke.dispatch.families.batchnorm import infer_flag

    p = lambda k: bufs[k].data_ptr()  # noqa: E731
    return {
        "Mean": p("rm"),
        "VarOrInvVar": p("rv"),
        "eps": eps,
        "inv_var": infer_flag(stat_form),
    }


def split_plan_label(cand: Any, plan: Any) -> str:
    return f"{cand.name}_sn{plan.sn}_sh{plan.sh}_nc{plan.n_chunk}_hc{plan.hw_chunk}"


class SplitRun:
    """Launches one compiled split pair with a fixed plan on fixed buffers.

    ``bufs`` holds device tensors: ``x gamma beta y rm rv`` and optionally
    ``rm_out rv_out mean invstd`` (see :func:`fwd_stat_values`); ``ws`` is the f32 workspace of at least
    ``batchnorm2d_split_dyn_workspace_floats(c, plan)`` elements. Without ``y`` the
    launch is statistics-only (null ``Y``).
    """

    def __init__(
        self,
        cand,
        plan,
        art_reduce,
        art_apply,
        *,
        n,
        c,
        h,
        w,
        bufs,
        ws,
        eps=1e-5,
        momentum=0.1,
    ):
        self.cand, self.plan = cand, plan
        # Keep the allocations alive: only raw addresses are retained below.
        self._keep = (bufs, ws)
        assert ws.numel() >= batchnorm2d_split_dyn_workspace_floats(c, plan)
        geom = {
            "N": n,
            "C": c,
            "H": h,
            "W": w,
            "NChunk": plan.n_chunk,
            "HwChunk": plan.hw_chunk,
            "SplitHw": plan.sh,
            "SplitN": plan.sn,
        }
        self.v_red = {"X": bufs["x"].data_ptr(), "Workspace": ws.data_ptr(), **geom}
        self.v_app = {
            "X": bufs["x"].data_ptr(),
            "Workspace": ws.data_ptr(),
            "Gamma": bufs["gamma"].data_ptr(),
            "Beta": bufs["beta"].data_ptr(),
            "Y": bufs["y"].data_ptr() if "y" in bufs else 0,
            **fwd_stat_values(bufs),
            "eps": eps,
            "momentum": momentum,
            **geom,
        }
        self.l_red = KernelLauncher.from_artifact(art_reduce)
        self.l_app = KernelLauncher.from_artifact(art_apply)
        grid = batchnorm2d_split_dyn_grid(c, plan)
        self.cfg = LaunchConfig(grid=grid, block=(cand.block_size, 1, 1))

    def __call__(self) -> None:
        self.l_red(self.v_red, config=self.cfg)
        self.l_app(self.v_app, config=self.cfg)


class SplitBwdRun:
    """Two-launch runner of one compiled dynamic split *backward* pair.

    ``bufs`` holds device tensors ``x dy scale mean invstd dx dscale dbias``;
    ``ws`` is the f32 workspace (at least ``cand.workspace_floats(c, plan)``).
    """

    def __init__(self, cand, plan, art_reduce, art_apply, *, n, c, h, w, bufs, ws):
        self.cand, self.plan = cand, plan
        # Keep the allocations alive: only raw addresses are retained below.
        self._keep = (bufs, ws)
        assert ws.numel() >= cand.workspace_floats(c, plan)
        geom = {
            "N": n,
            "C": c,
            "H": h,
            "W": w,
            "NChunk": plan.n_chunk,
            "HwChunk": plan.hw_chunk,
            "SplitHw": plan.sh,
            "SplitN": plan.sn,
        }
        self.v_red = {
            "X": bufs["x"].data_ptr(),
            "dY": bufs["dy"].data_ptr(),
            "Mean": bufs["mean"].data_ptr(),
            "InvStd": bufs["invstd"].data_ptr(),
            "Workspace": ws.data_ptr(),
            **geom,
        }
        self.v_app = {
            "X": bufs["x"].data_ptr(),
            "dY": bufs["dy"].data_ptr(),
            "Scale": bufs["scale"].data_ptr(),
            "Mean": bufs["mean"].data_ptr(),
            "InvStd": bufs["invstd"].data_ptr(),
            "Workspace": ws.data_ptr(),
            "dX": bufs["dx"].data_ptr(),
            "dScale": bufs["dscale"].data_ptr(),
            "dBias": bufs["dbias"].data_ptr(),
            **geom,
        }
        self.l_red = KernelLauncher.from_artifact(art_reduce)
        self.l_app = KernelLauncher.from_artifact(art_apply)
        self.cfg = LaunchConfig(
            grid=batchnorm2d_split_dyn_grid(c, plan), block=(cand.block_size, 1, 1)
        )

    def __call__(self) -> None:
        self.l_red(self.v_red, config=self.cfg)
        self.l_app(self.v_app, config=self.cfg)


def bwd_values(bufs, *, n, c, h, w):
    """Kernel argument dict of the single-launch backward kernels."""
    return {
        "X": bufs["x"].data_ptr(),
        "dY": bufs["dy"].data_ptr(),
        "Scale": bufs["scale"].data_ptr(),
        "Mean": bufs["mean"].data_ptr(),
        "InvStd": bufs["invstd"].data_ptr(),
        "dX": bufs["dx"].data_ptr(),
        "dScale": bufs["dscale"].data_ptr(),
        "dBias": bufs["dbias"].data_ptr(),
        "N": n,
        "C": c,
        "H": h,
        "W": w,
    }


def nhwc_plan_label(cand: Any, plan: Any) -> str:
    return f"{cand.name}_rc{plan.rows_per_cta}_s{plan.splits}"


class NhwcRun:
    """Launches one compiled NHWC candidate (one or two kernels) with a fixed plan.

    ``bufs`` holds device tensors in NHWC memory order: infer / train ``x gamma
    beta y rm rv`` (+ ``mean invstd`` for train); backward ``x dy scale mean
    invstd dx dscale dbias``.  ``ws`` is the f32 workspace of a split plan."""

    def __init__(
        self,
        cand,
        plan,
        arts,
        *,
        n,
        c,
        h,
        w,
        bufs,
        ws=None,
        eps=1e-5,
        momentum=0.1,
        stat_form="var_eps",
    ):
        from rocke.instances.common.batchnorm2d import batchnorm2d_nhwc_grid

        self.cand, self.plan = cand, plan
        # Keep the allocations alive: only raw addresses are retained below.
        self._keep = (bufs, ws)
        dims = {"N": n, "C": c, "H": h, "W": w}
        p = lambda k: bufs[k].data_ptr()  # noqa: E731
        geom = {"RowsPerCta": plan.rows_per_cta}
        if cand.variant == "split":
            assert ws is not None and ws.numel() >= cand.workspace_floats(c, plan)
            geom_apply = {**geom, "Splits": plan.splits}
            wsp = {"Workspace": ws.data_ptr()}
        else:
            geom_apply, wsp = {}, {}
        if cand.mode == "infer":
            vals = [
                {
                    "X": p("x"),
                    "Gamma": p("gamma"),
                    "Beta": p("beta"),
                    "Y": p("y") if "y" in bufs else 0,
                    **infer_stat_values(bufs, stat_form, eps),
                    **dims,
                    **geom,
                }
            ]
        elif cand.mode == "train":
            full = {
                "X": p("x"),
                "Gamma": p("gamma"),
                "Beta": p("beta"),
                "Y": p("y") if "y" in bufs else 0,
                **fwd_stat_values(bufs),
                "eps": eps,
                "momentum": momentum,
                **dims,
            }
            vals = (
                [full]
                if cand.variant == "fused"
                else [
                    {"X": p("x"), **wsp, **dims, **geom},
                    {**full, **wsp, **geom_apply},
                ]
            )
        else:
            full = {
                "X": p("x"),
                "dY": p("dy"),
                "Scale": p("scale"),
                "Mean": p("mean"),
                "InvStd": p("invstd"),
                "dX": p("dx"),
                "dScale": p("dscale"),
                "dBias": p("dbias"),
                **dims,
            }
            vals = (
                [full]
                if cand.variant == "fused"
                else [
                    {
                        "X": p("x"),
                        "dY": p("dy"),
                        "Mean": p("mean"),
                        "InvStd": p("invstd"),
                        **wsp,
                        **dims,
                        **geom,
                    },
                    {**full, **wsp, **geom_apply},
                ]
            )
        self.launchers = [KernelLauncher.from_artifact(a) for a in arts]
        self.vals = vals
        self.cfg = LaunchConfig(
            grid=batchnorm2d_nhwc_grid(c, plan), block=(cand.block_size, 1, 1)
        )

    def __call__(self) -> None:
        for l, v in zip(self.launchers, self.vals):
            l(v, config=self.cfg)


class McwRun:
    """Launches one compiled multi-channel-per-wave candidate (single kernel).

    ``bufs`` holds device tensors: train ``x gamma beta y rm rv mean invstd``;
    backward ``x dy scale mean invstd dx dscale dbias`` (NCHW memory order)."""

    def __init__(self, cand, art, *, n, c, h, w, bufs, eps=1e-5, momentum=0.1):
        from rocke.instances.common.batchnorm2d import batchnorm2d_mcw_grid

        self.cand = cand
        self._keep = bufs  # keep allocations alive (raw addresses only below)
        p = lambda k: bufs[k].data_ptr()  # noqa: E731
        dims = {"N": n, "C": c, "H": h, "W": w}
        if cand.mode == "train":
            self.vals = {
                "X": p("x"),
                "Gamma": p("gamma"),
                "Beta": p("beta"),
                "Y": p("y") if "y" in bufs else 0,
                **fwd_stat_values(bufs),
                "eps": eps,
                "momentum": momentum,
                **dims,
            }
        else:
            self.vals = bwd_values(bufs, n=n, c=c, h=h, w=w)
        self.launcher = KernelLauncher.from_artifact(art)
        self.cfg = LaunchConfig(
            grid=batchnorm2d_mcw_grid(c, cand.spec("fp16", "gfx950")),
            block=(cand.block_size, 1, 1),
        )

    def __call__(self) -> None:
        self.launcher(self.vals, config=self.cfg)


# --------------------------------------------------------------------- #
# Backward without saved statistics: statistics pass + backward launch(es)
# --------------------------------------------------------------------- #


class WsView:
    """The float range ``[off, off + n)`` of a device workspace. The runners only
    read ``data_ptr()`` / ``numel()`` of their buffers, so a view stands in for
    an allocation; it keeps the base buffer alive."""

    def __init__(self, base, off: int, n: int):
        self._base, self._off, self._n = base, int(off), int(n)

    def data_ptr(self) -> int:
        return self._base.data_ptr() + 4 * self._off

    def numel(self) -> int:
        return self._n


def recompute_views(bufs, ws, c: int, rplan):
    """Split one recompute workspace (see
    :class:`rocke.dispatch.families.batchnorm.BwdRecomputePlan`) into the buffers
    of the two phases. ``bufs`` are the backward buffers without ``mean`` /
    ``invstd``. Returns ``(bwd_bufs, stats_bufs, scratch)``: ``bwd_bufs`` read the
    recomputed statistics; ``stats_bufs`` hold ``x``, the statistic outputs and
    the backward ``scale`` standing in for ``gamma`` / ``beta`` (loaded, never
    used, by a statistics-only launch); ``scratch`` is the partials region both
    phases share."""
    assert ws.numel() >= rplan.workspace_floats, "recompute workspace too small"
    mean, inv = WsView(ws, 0, c), WsView(ws, c, c)
    scratch = WsView(ws, rplan.stats_floats, rplan.scratch_floats)
    stats_bufs = {
        "x": bufs["x"],
        "gamma": bufs["scale"],
        "beta": bufs["scale"],
        "mean": mean,
        "invstd": inv,
    }
    return {**bufs, "mean": mean, "invstd": inv}, stats_bufs, scratch


class DynTrainRun:
    """One launch of a compiled one-block dynamic training kernel on fixed buffers
    (``bufs`` as :func:`fwd_stat_values`; without ``y`` the launch is
    statistics-only)."""

    def __init__(self, art, spec, *, n, c, h, w, bufs, eps=1e-5, momentum=0.1):
        from rocke.instances.common.batchnorm2d import batchnorm2d_grid

        self._keep = bufs
        p = lambda k: bufs[k].data_ptr() if k in bufs else 0  # noqa: E731
        self.v = {
            "X": p("x"),
            "Gamma": p("gamma"),
            "Beta": p("beta"),
            "Y": p("y"),
            **fwd_stat_values(bufs),
            "N": n,
            "C": c,
            "H": h,
            "W": w,
            "eps": eps,
            "momentum": momentum,
        }
        self.launcher = KernelLauncher.from_artifact(art)
        self.cfg = LaunchConfig(
            grid=batchnorm2d_grid(c, spec, n=n, h=h, w=w),
            block=(spec.block_size, 1, 1),
        )

    def __call__(self) -> None:
        self.launcher(self.v, config=self.cfg)


class BwdRecomputeRun:
    """A backward run preceded by its statistics pass: ``stats_runs`` (callables,
    in order) then ``bwd_run``. Everything shares one workspace, so the launches
    must stay on one stream in this order."""

    def __init__(self, stats_runs, bwd_run):
        self.stats_runs, self.bwd_run = list(stats_runs), bwd_run

    def __call__(self) -> None:
        for r in self.stats_runs:
            r()
        self.bwd_run()

    def check(self) -> None:
        """Delegates to the runs that can fail (read-once exchanges)."""
        for r in (*self.stats_runs, self.bwd_run):
            if hasattr(r, "check"):
                r.check()


class SingleBwdRun:
    """One launch of a compiled single-launch dynamic backward kernel
    (``bufs`` as :func:`bwd_values`)."""

    def __init__(self, art, spec, *, n, c, h, w, bufs):
        from rocke.instances.common.batchnorm2d import batchnorm2d_bwd_grid

        self._keep = bufs
        self.v = bwd_values(bufs, n=n, c=c, h=h, w=w)
        self.launcher = KernelLauncher.from_artifact(art)
        self.cfg = LaunchConfig(
            grid=batchnorm2d_bwd_grid(c, spec), block=(spec.block_size, 1, 1)
        )

    def __call__(self) -> None:
        self.launcher(self.v, config=self.cfg)


class SingleBwdRsRun:
    """One launch of a compiled fused (statistics + backward) single-launch kernel
    (``bufs`` without ``mean`` / ``invstd``; ``eps`` is the kernel's scalar)."""

    def __init__(self, art, spec, *, n, c, h, w, bufs, eps=1e-5):
        from rocke.instances.common.batchnorm2d import batchnorm2d_bwd_grid

        self._keep = bufs
        self.v = bwd_values(
            {**bufs, "mean": _NullPtr, "invstd": _NullPtr}, n=n, c=c, h=h, w=w
        )
        del self.v["Mean"], self.v["InvStd"]
        self.v["eps"] = eps
        self.launcher = KernelLauncher.from_artifact(art)
        self.cfg = LaunchConfig(
            grid=batchnorm2d_bwd_grid(c, spec), block=(spec.block_size, 1, 1)
        )

    def __call__(self) -> None:
        self.launcher(self.v, config=self.cfg)


class _NullPtr:
    @staticmethod
    def data_ptr() -> int:
        return 0


def bwd_recompute_run(
    cand,
    rplan,
    plan,
    arts,
    stats_arts,
    *,
    n,
    c,
    h,
    w,
    bufs,
    ws,
    dtype,
    arch="gfx950",
    eps=1e-5,
    out_dtype="",
):
    """Backward of ``cand`` WITHOUT saved statistics: the statistics pass of
    ``rplan`` (:func:`rocke.dispatch.families.batchnorm.bwd_recompute_plan`), then
    the backward launch(es), as one callable.

    ``arts`` / ``stats_arts`` are the compiled kernels of the backward candidate
    and of its training twin in launch order (``compile_bwd_stats_cached`` for
    the latter); ``plan`` is the launch plan (``None`` for single-launch and
    multi-channel-per-wave kernels); ``bufs`` are the backward buffers without
    ``mean`` / ``invstd``; ``ws`` is an f32 workspace of at least
    ``rplan.workspace_floats`` elements (device ``data_ptr()`` / ``numel()``).
    Read-once kinds allocate their own zeroed barrier buffers. ``out_dtype`` is the
    ``dY`` dtype of a mixed backward (the statistics pass reads no ``dY`` and always
    runs the same-dtype training kernel)."""
    from rocke.dispatch.families import batchnorm as dsp

    dims = {"n": n, "c": c, "h": h, "w": w}
    if (
        rplan.stats_candidate is None
    ):  # fused single launch: statistics inside the kernel
        probe = dsp.BatchNormRequest(
            n=n,
            c=c,
            h=h,
            w=w,
            arch=arch,
            dtype=dtype,
            backward=True,
            saved=False,
            out_dtype=out_dtype,
        )
        return BwdRecomputeRun(
            [],
            SingleBwdRsRun(
                arts[0], cand.select_spec(probe), **dims, bufs=bufs, eps=eps
            ),
        )
    bwd_bufs, st_bufs, scratch = recompute_views(bufs, ws, c, rplan)
    twin = rplan.stats_candidate
    if isinstance(cand, dsp.BatchNormSplitCandidate):
        stats = SplitRun(
            twin,
            plan,
            *stats_arts,
            **dims,
            bufs=st_bufs,
            ws=scratch,
            eps=eps,
            momentum=0.0,
        )
        bwd = SplitBwdRun(cand, plan, *arts, **dims, bufs=bwd_bufs, ws=scratch)
    elif isinstance(cand, dsp.BatchNormNhwcCandidate):
        stats = NhwcRun(
            twin,
            plan,
            stats_arts,
            **dims,
            bufs=st_bufs,
            ws=scratch,
            eps=eps,
            momentum=0.0,
        )
        bwd = NhwcRun(cand, plan, arts, **dims, bufs=bwd_bufs, ws=scratch)
    elif isinstance(cand, dsp.BatchNormMcwCandidate):
        stats = McwRun(twin, stats_arts[0], **dims, bufs=st_bufs, eps=eps, momentum=0.0)
        bwd = McwRun(cand, arts[0], **dims, bufs=bwd_bufs)
    elif isinstance(cand, dsp.BatchNormRoCandidate):
        from benchmarks.common.norm_ro_launch import RoRun, new_sync

        (sync_s, err_s), (sync_b, err_b) = new_sync(c), new_sync(c)
        stats = RoRun(
            twin,
            plan,
            stats_arts[0],
            **dims,
            bufs=st_bufs,
            sync=sync_s,
            err=err_s,
            eps=eps,
            momentum=0.0,
        )
        bwd = RoRun(cand, plan, arts[0], **dims, bufs=bwd_bufs, sync=sync_b, err=err_b)
    else:  # single-launch one-block dynamic
        probe = dsp.BatchNormRequest(
            n=n,
            c=c,
            h=h,
            w=w,
            arch=arch,
            dtype=dtype,
            backward=True,
            out_dtype=out_dtype,
        )
        stats = DynTrainRun(
            stats_arts[0],
            twin.select_spec(
                dsp.BatchNormRequest(n=n, c=c, h=h, w=w, arch=arch, dtype=dtype)
            ),
            **dims,
            bufs=st_bufs,
            eps=eps,
            momentum=0.0,
        )
        bwd = SingleBwdRun(arts[0], cand.select_spec(probe), **dims, bufs=bwd_bufs)
    return BwdRecomputeRun([stats], bwd)
