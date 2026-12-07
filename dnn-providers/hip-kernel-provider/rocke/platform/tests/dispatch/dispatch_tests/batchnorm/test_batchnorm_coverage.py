# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only tests of the batchnorm2d kernel families beyond the base forward kernel.

Validity, runtime admission, launch plans, grids, workspace sizes and kernel names of
every spec kind (flat inference, dynamic split, single-launch and split backward,
NHWC, multi-channel-per-wave, read-once), the shipped-set sizes, the per-row candidate
enumeration, fp32 acceptance, and that every shipped kernel builds verifier-clean IR.
No GPU, no compiler, no torch.
"""

from __future__ import annotations

import dataclasses
import unittest

from rocke.core.verify import verify_or_raise
from rocke.dispatch.families import batchnorm as dsp
from rocke.instances.common import batchnorm2d as bn
from rocke.instances.common import batchnorm2d_ro as ro

ARCH = "gfx950"


def _req(n, c, h, w, **kw):
    kw.setdefault("arch", ARCH)
    return dsp.BatchNormRequest(n=n, c=c, h=h, w=w, **kw)


class TestRequestAndWaveGuards(unittest.TestCase):
    def test_forward_support_refuses_backward_requests(self):
        req = _req(64, 64, 56, 56, backward=True)
        for cand in (
            list(dsp.batchnorm_candidates())
            + list(dsp.flat_infer_batchnorm_candidates())
            + list(dsp.dynamic_batchnorm_candidates())
        ):
            ok, _ = cand._supports(req)
            self.assertFalse(ok, cand.name)

    def test_non_bool_flags_are_refused(self):
        for kw in ({"backward": "false"}, {"training": "no"}):
            self.assertTrue(dsp._request_errors(_req(8, 8, 8, 8, **kw)), kw)

    def test_wave_size_must_be_a_positive_power_of_two(self):
        cases = (
            (bn.BatchNorm2DBwdSpec, bn.is_valid_bwd_spec),
            (bn.BatchNorm2DSplitDynSpec, bn.is_valid_split_dyn_spec),
            (bn.BatchNorm2DFlatInferSpec, bn.is_valid_flat_infer_spec),
            (
                lambda **kw: bn.BatchNorm2DSplitSpec(
                    n=1, c=64, h=8, w=8, split_hw=2, **kw
                ),
                bn.is_valid_split_spec,
            ),
            (bn.BatchNorm2DNhwcSpec, bn.is_valid_nhwc_spec),
            (bn.BatchNorm2DMcwSpec, bn.is_valid_mcw_spec),
            (ro.BatchNorm2DRoSpec, ro.is_valid_ro_spec),
        )
        for cls, valid in cases:
            for ws in (0, -64, 48):
                ok, why = valid(cls(wave_size=ws), ARCH)
                self.assertFalse(ok, (valid.__name__, ws))
                self.assertIn("wave_size", why)

    def test_requests_of_2_pow_31_elements_are_refused(self):
        # n*c*h*w >= 2**31 would wrap every kernel's i32 flat indexes.
        big = _req(1 << 15, 1 << 8, 16, 16)
        self.assertEqual(int(big.n) * int(big.c) * int(big.h) * int(big.w), 1 << 31)
        self.assertTrue(dsp._request_errors(big))
        for backward in (False, True):
            req = _req(1 << 15, 1 << 8, 16, 16, backward=backward)
            for cand in dsp.dynamic_batchnorm_split_candidates():
                self.assertEqual(cand.plans(req), ())
            for cand in dsp.dynamic_batchnorm_bwd_candidates():
                self.assertFalse(cand._supports(req)[0], cand.name)
        self.assertFalse(dsp._request_errors(_req(1 << 15, 1 << 8, 16, 15)))

    def test_read_once_admits_bf16(self):
        cands = dsp.dynamic_batchnorm_ro_candidates(False, "bf16")
        plans = [
            p for c in cands for p in c.plans("bf16", 64, 64, 56, 56, max_resident=4096)
        ]
        self.assertTrue(plans)


class TestTrainingRows(unittest.TestCase):
    """Training with one sample per channel (N * H * W == 1) is refused at the dispatch
    entry points; inference and backward (also without saved statistics) are not, and the
    candidates themselves still admit it (the statistics pass of a backward without saved
    statistics is a training kernel over such a tensor)."""

    def test_training_forward_refuses_one_row(self):
        for dtype in ("fp16", "bf16", "fp32"):
            for layout in ("nchw", "nhwc"):
                req = _req(1, 8, 1, 1, training=True, dtype=dtype, layout=layout)
                errs = dsp.batchnorm_request_errors(req)
                self.assertTrue(any("N * spatial > 1" in e for e in errs), errs)
        self.assertTrue(dsp.bn_train_rows_error(1))
        self.assertEqual(dsp.bn_train_rows_error(2), "")

    def test_entry_points_refuse_one_row(self):
        req = _req(1, 8, 1, 1, training=True)
        with self.assertRaises(ValueError) as cm:
            dsp.dispatch_batchnorm(req)
        self.assertIn("N * spatial > 1", str(cm.exception))
        self.assertEqual(dsp.dispatch_batchnorm_all(req), ())
        self.assertEqual(dsp.batchnorm_sweep_space(req), ())
        self.assertEqual(dsp.dynamic_batchnorm_candidates_for(req), ())

    def test_two_rows_infer_and_backward_pass(self):
        self.assertEqual(dsp.batchnorm_request_errors(_req(2, 8, 1, 1)), [])
        self.assertEqual(
            dsp.batchnorm_request_errors(_req(1, 8, 1, 1, training=False)), []
        )
        for saved in (True, False):
            req = _req(1, 8, 1, 1, training=True, backward=True, saved=saved)
            self.assertEqual(dsp.batchnorm_request_errors(req), [])
        self.assertTrue(dsp.dispatch_batchnorm_all(_req(1, 8, 1, 1, training=False)))

    def test_candidates_admit_one_row_training(self):
        # the statistics twin of a no-saved backward runs the training kernel at M == 1
        req = _req(1, 8, 1, 1, training=True)
        self.assertTrue(
            any(c.admits(req)[0] for c in dsp.dynamic_batchnorm_candidates())
        )


class TestParamDtypes(unittest.TestCase):
    """Every per-channel parameter and statistic is f32 whatever the I/O dtype, in
    every kind, so a forward launch feeds backward directly and no kind needs a
    host-side cast of Gamma / Beta / statistics."""

    PER_CHANNEL = {
        "Gamma",
        "Beta",
        "Scale",
        "Mean",
        "VarOrInvVar",
        "InvStd",
        "RunningMeanIn",
        "RunningVarIn",
        "RunningMeanOut",
        "RunningVarOut",
        "SavedMean",
        "SavedInvStd",
    }
    FWD_STATS = (
        "RunningMeanIn",
        "RunningVarIn",
        "RunningMeanOut",
        "RunningVarOut",
        "SavedMean",
        "SavedInvStd",
    )

    @classmethod
    def _per_channel_types(cls, kernel):
        return {
            p.name: p.type.pointee.name
            for p in kernel.params
            if p.name in cls.PER_CHANNEL
        }

    @staticmethod
    def _names(kernel):
        return [p.name for p in kernel.params]

    def _train_kernels(self, dt):
        v = 4
        out = {
            "static": bn.build_batchnorm2d(
                bn.BatchNorm2DSpec(n=4, c=8, h=8, w=8, dtype=dt)
            ),
            "dynamic": bn.build_batchnorm2d(
                bn.BatchNorm2DSpec(n=1, c=1, h=1, w=1, dtype=dt, dynamic=True)
            ),
            "split_apply": bn.build_batchnorm2d_split_dyn_apply(
                bn.BatchNorm2DSplitDynSpec(dtype=dt, vec=v)
            ),
            "mcw_train": bn.build_batchnorm2d_mcw_train(
                bn.BatchNorm2DMcwSpec(mode="train", dtype=dt)
            ),
            "ro_train": ro.build_batchnorm2d_ro_train(
                ro.BatchNorm2DRoSpec(dtype=dt, vec=v)
            ),
        }
        if dt != "f32":
            out["nhwc_train"] = bn.build_batchnorm2d_nhwc(
                bn.BatchNorm2DNhwcSpec(mode="train", dtype=dt), "fused"
            )
            out["split_combine"] = bn.build_batchnorm2d_combine_apply(
                bn.BatchNorm2DSplitSpec(n=2, c=8, h=64, w=64, dtype=dt, split_hw=4)
            )
        return out

    def _bwd_kernels(self, dt):
        v = 4
        out = {
            "bwd": bn.build_batchnorm2d_bwd_dynamic(bn.BatchNorm2DBwdSpec(dtype=dt)),
            "bwd_split_reduce": bn.build_batchnorm2d_bwd_split_reduce(
                bn.BatchNorm2DBwdSplitSpec(dtype=dt, vec=v)
            ),
            "bwd_split_apply": bn.build_batchnorm2d_bwd_split_apply(
                bn.BatchNorm2DBwdSplitSpec(dtype=dt, vec=v)
            ),
            "mcw_bwd": bn.build_batchnorm2d_mcw_bwd(
                bn.BatchNorm2DMcwSpec(mode="bwd", dtype=dt)
            ),
            "ro_bwd": ro.build_batchnorm2d_ro_bwd(
                ro.BatchNorm2DRoSpec(dtype=dt, vec=v)
            ),
        }
        if dt != "f32":
            out["nhwc_bwd"] = bn.build_batchnorm2d_nhwc(
                bn.BatchNorm2DNhwcSpec(mode="bwd", dtype=dt), "fused"
            )
        return out

    def test_training_kinds_take_f32_params_and_in_out_stats(self):
        for dt in ("f16", "bf16", "f32"):
            for name, kernel in self._train_kernels(dt).items():
                got = self._per_channel_types(kernel)
                self.assertEqual(set(got.values()), {"f32"}, (dt, name))
                self.assertTrue(
                    {"Gamma", "Beta", *self.FWD_STATS} <= set(got), (dt, name)
                )
                names = self._names(kernel)
                self.assertEqual(
                    [n for n in names if n in self.FWD_STATS], list(self.FWD_STATS)
                )
                self.assertNotIn("RunningMean", names)
                self.assertIn("momentum", names)

    def test_backward_kinds_read_f32_saved_stats(self):
        for dt in ("f16", "bf16", "f32"):
            for name, kernel in self._bwd_kernels(dt).items():
                got = self._per_channel_types(kernel)
                self.assertEqual(set(got.values()), {"f32"}, (dt, name))
                self.assertTrue({"Mean", "InvStd"} <= set(got), (dt, name))

    def test_inference_kinds_take_one_stat_param_and_the_runtime_flag(self):
        for dt in ("f16", "bf16", "f32"):
            kernels = {
                "static": bn.build_batchnorm2d(
                    bn.BatchNorm2DSpec(n=4, c=8, h=8, w=8, dtype=dt, training=False)
                ),
                "dynamic": bn.build_batchnorm2d(
                    bn.BatchNorm2DSpec(
                        n=1, c=1, h=1, w=1, dtype=dt, dynamic=True, training=False
                    )
                ),
                "nhwc": bn.build_batchnorm2d_nhwc(
                    bn.BatchNorm2DNhwcSpec(
                        mode="infer", dtype=dt, vec=4 if dt == "f32" else 8
                    ),
                    "infer",
                ),
            }
            if dt != "f32":
                kernels["flat"] = bn.build_batchnorm2d_flat_infer(
                    bn.BatchNorm2DFlatInferSpec(dtype=dt)
                )
            for name, kernel in kernels.items():
                got = self._per_channel_types(kernel)
                self.assertEqual(
                    set(got), {"Gamma", "Beta", "Mean", "VarOrInvVar"}, (dt, name)
                )
                self.assertEqual(set(got.values()), {"f32"}, (dt, name))
                names = self._names(kernel)
                # eps is always present, the runtime flag follows it
                self.assertIn("eps", names, (dt, name))
                self.assertEqual(names.index("inv_var"), names.index("eps") + 1)
                self.assertNotIn("momentum", names, (dt, name))
                self.assertFalse(
                    {n for n in names if n.startswith(("Running", "Saved"))},
                    (dt, name),
                )

    def test_training_kinds_have_no_inference_flag(self):
        for dt in ("f16", "bf16", "f32"):
            for name, kernel in self._train_kernels(dt).items():
                self.assertNotIn("inv_var", self._names(kernel), (dt, name))
                self.assertNotIn("VarOrInvVar", self._names(kernel), (dt, name))

    def test_running_and_saved_outputs_are_runtime_optional(self):
        # a null-pointer test, not a compile flag: the same kernel serves all four
        # present / absent combinations, and the IR carries the pointer tests
        for name, kernel in self._train_kernels("f16").items():
            self.assertIn("global_ptr_to_i64", str(kernel), name)


class TestKernelNameUniqueness(unittest.TestCase):
    """The AOT cache and the kernel symbols are keyed by the kernel name, so two
    specs that build different code must never share one (the train / inference
    collision this guards against once served a wrong binary)."""

    DTYPES = ("fp16", "bf16", "fp32")

    @staticmethod
    def _record(seen, kind, name, spec):
        ident = (
            type(spec).__name__,
            kind,
            tuple(sorted(dataclasses.asdict(spec).items())),
        )
        other = seen.setdefault(name, ident)
        assert (
            other == ident
        ), f"kernel name {name!r} shared by two specs:\n{other}\n{ident}"

    def test_forward_candidates_never_collide(self):
        seen = {}
        for dtype in self.DTYPES:
            for training in (True, False):
                for shape in ((4, 32, 14, 14), (8, 16, 7, 7)):
                    req = _req(*shape, training=training, dtype=dtype)
                    for cand in dsp.dynamic_batchnorm_candidates():
                        if cand.admits(req)[0]:
                            spec = cand.select_spec(req)
                            self._record(seen, "fwd", spec.kernel_name(), spec)
        # no name carries a statistic form any more
        self.assertFalse([n for n in seen if "ivar" in n])
        self.assertTrue(any("train" not in n for n in seen))

    def test_static_forward_never_collides(self):
        seen = {}
        for dtype in self.DTYPES:
            for training in (True, False):
                req = _req(4, 32, 14, 14, training=training, dtype=dtype)
                for cand in dsp.batchnorm_candidates():
                    if cand.admits(req)[0]:
                        spec = cand.select_spec(req)
                        self._record(seen, "static", spec.kernel_name(), spec)

    def test_nhwc_never_collides(self):
        seen = {}
        for dtype in ("f16", "bf16", "f32"):
            for mode in ("infer", "train", "bwd"):
                for cand in dsp.dynamic_batchnorm_nhwc_candidates(mode):
                    spec = cand.spec(dtype, ARCH)
                    if not bn.is_valid_nhwc_spec(spec, ARCH)[0]:
                        continue
                    for kind in cand.kinds:
                        self._record(seen, kind, spec.kernel_name(kind), spec)

    def test_flat_never_collides(self):
        seen = {}
        for dtype in ("fp16", "bf16"):
            req = _req(2, 64, 16, 16, training=False, dtype=dtype)
            for cand in dsp.flat_infer_batchnorm_candidates():
                if cand.admits(req)[0]:
                    spec = cand.select_spec(req)
                    self._record(seen, "flat", spec.kernel_name(), spec)
        self.assertTrue(seen)


class TestRequestFields(unittest.TestCase):
    def test_new_fields_are_validated(self):
        self.assertEqual(dsp._request_errors(_req(2, 4, 4, 4)), [])
        self.assertTrue(dsp._request_errors(_req(2, 4, 4, 4, layout="chwn")))
        self.assertTrue(dsp._request_errors(_req(2, 4, 4, 4, stat_form="x")))
        self.assertTrue(dsp._request_errors(_req(2, 4, 4, 4, running=1)))
        self.assertTrue(dsp._request_errors(_req(2, 4, 4, 4, saved="yes")))
        # stat_form is an inference choice
        self.assertTrue(dsp._request_errors(_req(2, 4, 4, 4, stat_form="inv_var")))
        self.assertTrue(
            dsp._request_errors(_req(2, 4, 4, 4, backward=True, stat_form="inv_var"))
        )
        self.assertEqual(
            dsp._request_errors(_req(2, 4, 4, 4, training=False, stat_form="inv_var")),
            [],
        )

    def test_stat_form_picks_the_runtime_flag_not_the_kernel(self):
        # both forms select the same specs / kernel names: one kernel serves both
        got = {}
        for sf in ("var_eps", "inv_var"):
            req = _req(4, 32, 14, 14, training=False, dtype="fp16", stat_form=sf)
            res = dsp.dispatch_batchnorm_all(req)
            self.assertTrue(res)
            got[sf] = [r.spec.kernel_name() for r in res]
            self.assertFalse(hasattr(res[0].spec, "stat_form"))
        self.assertEqual(got["var_eps"], got["inv_var"])
        self.assertEqual(dsp.infer_flag("var_eps"), 0)
        self.assertEqual(dsp.infer_flag("inv_var"), 1)

    def test_nchw_candidates_refuse_nhwc_layout(self):
        req = _req(4, 32, 14, 14, layout="nhwc")
        for cand in list(dsp.batchnorm_candidates()) + list(
            dsp.dynamic_batchnorm_candidates()
        ):
            self.assertFalse(cand._supports(req)[0], cand.name)
        self.assertEqual(dsp.dispatch_batchnorm_all(req), ())
        for cand in dsp.dynamic_batchnorm_split_candidates():
            self.assertEqual(cand.plans(req), ())

    def test_abi_version_is_v5(self):
        self.assertEqual(dsp.BATCHNORM_ABI_VERSION, "hipkg-batchnorm2d/v5")
        for cand in dsp.batchnorm_candidates():
            self.assertEqual(cand.abi_version, dsp.BATCHNORM_ABI_VERSION)
            break


class TestShippedSets(unittest.TestCase):
    def test_mcw_shipped_set_has_58_candidates(self):
        sizes = {k: len(v) for k, v in dsp._MCW_SHIPPED.items()}
        self.assertEqual(sum(sizes.values()), 58)
        total = 0
        for mode in ("train", "bwd"):
            for dtype in ("fp16", "bf16", "fp32"):
                got = dsp.shipped_batchnorm_mcw_candidates(mode, dtype)
                self.assertEqual(len(got), sizes[(dtype, mode)], (mode, dtype))
                total += len(got)
        self.assertEqual(total, 58)

    def test_mcw_shipped_candidates_are_valid_specs(self):
        for mode in ("train", "bwd"):
            for dtype in ("f16", "bf16", "f32"):
                d = {"f16": "fp16", "f32": "fp32"}.get(dtype, dtype)
                for cand in dsp.shipped_batchnorm_mcw_candidates(mode, d):
                    ok, why = bn.is_valid_mcw_spec(cand.spec(dtype, ARCH), ARCH)
                    self.assertTrue(ok, f"{cand.name} {dtype}: {why}")

    def test_nhwc_shipped_set_has_114_kernels(self):
        kernels = 0
        for mode in ("infer", "train", "bwd"):
            cands = dsp.dynamic_batchnorm_nhwc_candidates(mode)
            self.assertEqual(len({c.name for c in cands}), len(cands))
            kernels += sum(len(c.kinds) for c in cands)
        # 68 (16-bit shipped set) + vec=1 + f32-only infer + fused geometries
        self.assertEqual(kernels, 114)
        self.assertEqual(
            [
                len(dsp.dynamic_batchnorm_nhwc_candidates(m))
                for m in ("infer", "train", "bwd")
            ],
            [22, 26, 26],
        )

    def test_nhwc_shipped_geometries_are_valid(self):
        for mode in ("infer", "train", "bwd"):
            for cand in dsp.dynamic_batchnorm_nhwc_candidates(mode):
                for dtype in ("f16", "bf16") + (("f32",) if cand.f32_only else ()):
                    ok, why = bn.is_valid_nhwc_spec(cand.spec(dtype, ARCH), ARCH)
                    self.assertTrue(ok, f"{cand.name} {dtype}: {why}")

    def test_registered_set_sizes(self):
        self.assertEqual(len(dsp.flat_infer_batchnorm_candidates()), 84)
        self.assertEqual(len(dsp.dynamic_batchnorm_candidates()), 480 + 84)
        self.assertEqual(len(dsp.dynamic_batchnorm_bwd_candidates()), 168)
        self.assertEqual(len(dsp.dynamic_batchnorm_split_candidates()), 18)
        self.assertEqual(len(dsp.dynamic_batchnorm_bwd_split_candidates()), 18)

    def test_candidate_names_are_unique(self):
        for group in (
            dsp.dynamic_batchnorm_candidates(),
            dsp.dynamic_batchnorm_bwd_candidates(),
            dsp.dynamic_batchnorm_split_candidates(),
            dsp.dynamic_batchnorm_bwd_split_candidates(),
            dsp.dynamic_batchnorm_mcw_candidates("train"),
            dsp.dynamic_batchnorm_mcw_candidates("bwd"),
            dsp.dynamic_batchnorm_ro_candidates(False),
            dsp.dynamic_batchnorm_ro_candidates(True),
        ):
            names = [c.name for c in group]
            self.assertEqual(len(names), len(set(names)))
        # a forward and a backward candidate never share a kernel name
        fwd = {bn.BatchNorm2DSplitDynSpec().kernel_name("reduce")}
        self.assertNotIn(bn.BatchNorm2DBwdSplitSpec().kernel_name("reduce"), fwd)


class TestForwardSpecs(unittest.TestCase):
    def _dyn(self, **kw):
        base = dict(n=1, c=1, h=1, w=1, dynamic=True, training=True)
        base.update(kw)
        return bn.BatchNorm2DSpec(**base)

    def test_f32_vec_rules(self):
        self.assertTrue(bn.is_valid_spec(self._dyn(dtype="f32", vec=4), ARCH)[0])
        self.assertTrue(bn.is_valid_spec(self._dyn(dtype="f32", vec=2), ARCH)[0])
        self.assertFalse(bn.is_valid_spec(self._dyn(dtype="f32", vec=8), ARCH)[0])
        self.assertTrue(bn.is_valid_spec(self._dyn(dtype="f16", vec=8), ARCH)[0])

    def test_stat_form_is_not_a_spec_field(self):
        # the form is a runtime kernel argument: no spec field, no name flag
        self.assertFalse(hasattr(self._dyn(training=False), "stat_form"))
        with self.assertRaises(TypeError):
            self._dyn(training=False, stat_form="inv_var")
        self.assertNotIn("ivar", self._dyn(training=False).kernel_name())

    def test_train_and_infer_kernel_names_differ(self):
        # one candidate serves both modes; the AOT cache is keyed by this name
        train = self._dyn().kernel_name()
        infer = self._dyn(training=False).kernel_name()
        self.assertNotEqual(train, infer)
        self.assertIn("train", train)
        self.assertNotIn("train", infer)
        self.assertIn("dyn", train)

    def test_dtype_is_part_of_the_kernel_name(self):
        names = {self._dyn(dtype=d).kernel_name() for d in ("f16", "bf16", "f32")}
        self.assertEqual(len(names), 3)

    def test_dynamic_candidates_accept_f32(self):
        for training in (True, False):
            req = _req(4, 32, 14, 14, training=training, dtype="fp32")
            admitted = [
                c for c in dsp.dynamic_batchnorm_candidates() if c.admits(req)[0]
            ]
            self.assertTrue(admitted, f"no f32 candidate (training={training})")
            for cand in admitted:
                self.assertEqual(cand.select_spec(req).dtype, "f32")
                spec = cand.select_spec(req)
                if isinstance(spec, bn.BatchNorm2DFlatInferSpec):
                    self.assertTrue(bn.is_valid_flat_infer_spec(spec, ARCH)[0])
                else:
                    self.assertTrue(bn.is_valid_spec(spec, ARCH)[0])


class TestFlatInfer(unittest.TestCase):
    def test_spec_validity(self):
        S = bn.BatchNorm2DFlatInferSpec
        self.assertTrue(bn.is_valid_flat_infer_spec(S(), ARCH)[0])
        self.assertFalse(bn.is_valid_flat_infer_spec(S(dtype="f32"), ARCH)[0])
        self.assertFalse(bn.is_valid_flat_infer_spec(S(vec=1, aligned=False), ARCH)[0])
        self.assertFalse(bn.is_valid_flat_infer_spec(S(block_size=100), ARCH)[0])
        self.assertFalse(bn.is_valid_flat_infer_spec(S(unroll=3), ARCH)[0])

    def test_admission_aligned_vs_unaligned(self):
        al = bn.BatchNorm2DFlatInferSpec(vec=8, aligned=True)
        un = bn.BatchNorm2DFlatInferSpec(vec=8, aligned=False)
        self.assertTrue(bn.flat_infer_admits(al, 2, 4, 8, 8)[0])  # hw 64 % 8 == 0
        self.assertFalse(bn.flat_infer_admits(al, 2, 4, 3, 5)[0])
        self.assertTrue(
            bn.flat_infer_admits(un, 2, 8, 3, 5)[0]
        )  # hw 15, total 240 % 8 == 0
        self.assertFalse(bn.flat_infer_admits(un, 2, 4, 8, 8)[0])
        self.assertFalse(bn.flat_infer_admits(un, 1, 1, 1, 7)[0])  # hw < vec

    def test_grid_covers_the_tensor(self):
        spec = bn.BatchNorm2DFlatInferSpec(block_size=256, vec=4, unroll=2)
        self.assertEqual(spec.tile_elems, 2048)
        self.assertEqual(bn.batchnorm2d_flat_infer_grid(2, 3, 32, 32, spec), (3, 1, 1))
        self.assertEqual(bn.batchnorm2d_flat_infer_grid(1, 1, 1, 1, spec), (1, 1, 1))

    def test_inference_only_and_row_class_enumeration(self):
        req = _req(8, 64, 14, 14, training=False)
        flat = [c for c in dsp.flat_infer_batchnorm_candidates() if c.admits(req)[0]]
        self.assertTrue(flat)
        # hw 196: vec 8 only unaligned, vec 4 / 2 / 1 aligned
        for c in flat:
            self.assertEqual(
                c.spec_id.endswith("_al"), "_v8_" not in c.spec_id, c.spec_id
            )
        req_t = _req(8, 64, 14, 14, training=True)
        self.assertFalse(
            [c for c in dsp.flat_infer_batchnorm_candidates() if c.admits(req_t)[0]]
        )
        odd = _req(8, 64, 7, 7, training=False)  # hw 49: only vec 1 is aligned
        got = [c for c in dsp.flat_infer_batchnorm_candidates() if c.admits(odd)[0]]
        aligned = [c for c in got if c.spec_id.endswith("_al")]
        self.assertTrue(aligned)
        self.assertTrue(all("_v1_" in c.spec_id for c in aligned))
        self.assertTrue([c for c in got if not c.spec_id.endswith("_al")])


class TestSplit(unittest.TestCase):
    def test_validity_per_dtype(self):
        S = bn.BatchNorm2DSplitDynSpec
        self.assertTrue(bn.is_valid_split_dyn_spec(S(vec=8), ARCH)[0])
        self.assertFalse(bn.is_valid_split_dyn_spec(S(dtype="f32", vec=8), ARCH)[0])
        self.assertTrue(bn.is_valid_split_dyn_spec(S(dtype="f32", vec=4), ARCH)[0])
        self.assertFalse(bn.is_valid_split_dyn_spec(S(vec=3), ARCH)[0])
        self.assertTrue(
            bn.is_valid_split_dyn_spec(bn.BatchNorm2DBwdSplitSpec(), ARCH)[0]
        )

    def test_plan_geometry(self):
        spec = bn.BatchNorm2DSplitDynSpec(block_size=128, vec=4)
        plan = bn.batchnorm2d_split_plan(spec, 4, 32, 32, sn_req=2, sh_req=2)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.hw_chunk % (128 * 4), 0)
        self.assertEqual((plan.sn, plan.sh), (2, 2))
        self.assertEqual(plan.splits, 4)
        self.assertGreaterEqual(plan.n_chunk * plan.sn, 4)
        self.assertGreaterEqual(plan.hw_chunk * plan.sh, 32 * 32)
        # a single split is not a split plan
        self.assertIsNone(
            bn.batchnorm2d_split_plan(spec, 4, 32, 32, sn_req=1, sh_req=1)
        )
        # no more splits than threads
        self.assertIsNone(
            bn.batchnorm2d_split_plan(spec, 1024, 32, 32, sn_req=1024, sh_req=1)
        )

    def test_grid_and_workspace(self):
        spec = bn.BatchNorm2DSplitDynSpec(block_size=128, vec=4)
        plan = bn.batchnorm2d_split_plan(spec, 4, 32, 32, sn_req=2, sh_req=2)
        self.assertEqual(
            bn.batchnorm2d_split_dyn_grid(64, plan), (64, plan.sn, plan.sh)
        )
        fwd = bn.batchnorm2d_split_dyn_workspace_floats(64, plan)
        self.assertGreaterEqual(
            fwd, 64 * plan.splits * 3
        )  # (mean, M2, count) per split
        self.assertGreater(fwd, 0)
        self.assertEqual(
            bn.batchnorm2d_bwd_split_workspace_floats(64, plan), 64 * plan.splits * 2
        )

    def test_kernel_names(self):
        spec = bn.BatchNorm2DSplitDynSpec(fast_reduce=True)
        red, app = spec.kernel_name("reduce"), spec.kernel_name("apply")
        self.assertNotEqual(red, app)
        self.assertIn("reduce", red)
        self.assertIn("fr", red)
        self.assertNotEqual(
            red, bn.BatchNorm2DBwdSplitSpec(fast_reduce=True).kernel_name("reduce")
        )

    def test_candidate_plans_respect_the_cta_window(self):
        req = _req(32, 128, 56, 56, dtype="fp16")
        cands = [
            c for c in dsp.dynamic_batchnorm_split_candidates() if c.admits(req)[0]
        ]
        self.assertTrue(cands)
        for cand in cands:
            for plan in cand.plans(req):
                ctas = req.c * plan.splits
                self.assertTrue(dsp._SPLIT_MIN_CTAS <= ctas <= dsp._SPLIT_MAX_CTAS)
        # training forward only
        self.assertFalse(
            [
                c
                for c in dsp.dynamic_batchnorm_split_candidates()
                if c.plans(_req(32, 128, 56, 56, training=False))
            ]
        )

    def test_split_backward_candidates_follow_the_backward_flag(self):
        fwd = _req(32, 128, 56, 56)
        bwd = _req(32, 128, 56, 56, backward=True)
        self.assertTrue(
            any(c.plans(bwd) for c in dsp.dynamic_batchnorm_bwd_split_candidates())
        )
        self.assertFalse(
            any(c.plans(fwd) for c in dsp.dynamic_batchnorm_bwd_split_candidates())
        )
        self.assertFalse(
            any(c.plans(bwd) for c in dsp.dynamic_batchnorm_split_candidates())
        )


class TestBackward(unittest.TestCase):
    def test_validity(self):
        S = bn.BatchNorm2DBwdSpec
        self.assertTrue(bn.is_valid_bwd_spec(S(), ARCH)[0])
        self.assertTrue(bn.is_valid_bwd_spec(S(dtype="f32", vec=4), ARCH)[0])
        self.assertFalse(bn.is_valid_bwd_spec(S(dtype="f32", vec=8), ARCH)[0])
        self.assertFalse(bn.is_valid_bwd_spec(S(block_size=256, n_groups=3), ARCH)[0])
        self.assertFalse(
            bn.is_valid_bwd_spec(S(block_size=100, fast_reduce=True), ARCH)[0]
        )

    def test_grid_and_name(self):
        self.assertEqual(
            bn.batchnorm2d_bwd_grid(64, bn.BatchNorm2DBwdSpec(channels_per_block=4)),
            (16, 1, 1),
        )
        name = bn.BatchNorm2DBwdSpec(
            channels_per_block=2, n_groups=4, fast_reduce=True
        ).kernel_name()
        for token in ("bwd", "cpb2", "ng4", "fr", "dyn"):
            self.assertIn(token, name)

    def test_row_class_enumeration(self):
        # backward requests only reach backward candidates, admission follows cpb / ng divisibility
        bwd = _req(8, 64, 14, 14, backward=True)
        got = [c for c in dsp.dynamic_batchnorm_bwd_candidates() if c.admits(bwd)[0]]
        self.assertTrue(got)
        self.assertTrue(any("_ng8" in c.spec_id for c in got))
        self.assertTrue(any("_cpb8" in c.spec_id for c in got))
        odd = _req(
            3, 12, 14, 14, backward=True
        )  # n=3 admits ng 1 only, c=12 admits cpb 1, 2, 4
        names = [
            c.spec_id
            for c in dsp.dynamic_batchnorm_bwd_candidates()
            if c.admits(odd)[0]
        ]
        self.assertFalse(any("_ng" in n for n in names))
        self.assertFalse(any("_cpb8" in n for n in names))
        self.assertTrue(any("_cpb4" in n for n in names))
        fwd = _req(8, 64, 14, 14)
        self.assertFalse(
            [c for c in dsp.dynamic_batchnorm_bwd_candidates() if c.admits(fwd)[0]]
        )

    def test_backward_accepts_f32(self):
        req = _req(8, 64, 14, 14, backward=True, dtype="fp32")
        self.assertTrue(
            [c for c in dsp.dynamic_batchnorm_bwd_candidates() if c.admits(req)[0]]
        )


class TestNhwc(unittest.TestCase):
    def test_spec_validity(self):
        S = bn.BatchNorm2DNhwcSpec
        self.assertTrue(bn.is_valid_nhwc_spec(S(), ARCH)[0])
        self.assertTrue(bn.is_valid_nhwc_spec(S(dtype="f32", vec=4), ARCH)[0])
        self.assertTrue(bn.is_valid_nhwc_spec(S(dtype="f32", vec=1, tx=1), ARCH)[0])
        self.assertFalse(bn.is_valid_nhwc_spec(S(dtype="f32", vec=8), ARCH)[0])
        self.assertTrue(bn.is_valid_nhwc_spec(S(vec=1), ARCH)[0])
        self.assertFalse(bn.is_valid_nhwc_spec(S(dtype="f64"), ARCH)[0])
        self.assertFalse(bn.is_valid_nhwc_spec(S(tx=6), ARCH)[0])
        self.assertFalse(bn.is_valid_nhwc_spec(S(mode="bogus"), ARCH)[0])
        self.assertFalse(bn.is_valid_nhwc_spec(S(vec=3), ARCH)[0])

    def test_admission(self):
        spec = bn.BatchNorm2DNhwcSpec(tx=8, vec=8)  # 64-channel tile
        self.assertTrue(bn.nhwc_admits(spec, 4, 128, 8, 8)[0])
        self.assertFalse(bn.nhwc_admits(spec, 4, 100, 8, 8)[0])  # C % vec
        self.assertFalse(bn.nhwc_admits(spec, 4, 32, 8, 8)[0])  # tile more than twice C
        self.assertFalse(bn.nhwc_admits(spec, 0, 128, 8, 8)[0])

    def test_plans_grid_and_workspace(self):
        spec = bn.BatchNorm2DNhwcSpec(
            mode="train", block_size=256, tx=8, vec=4, unroll=4
        )
        n, c, h, w = 32, 64, 16, 16
        plans = bn.batchnorm2d_nhwc_plans(spec, "split", n, c, h, w)
        self.assertTrue(plans)
        rows = n * h * w
        for p in plans:
            self.assertEqual(p.splits, -(-rows // p.rows_per_cta))
            self.assertEqual(p.rows_per_cta % (spec.ty * spec.unroll), 0)
            self.assertEqual(bn.batchnorm2d_nhwc_grid(c, p), (p.splits, p.tiles, 1))
            self.assertEqual(
                bn.batchnorm2d_nhwc_workspace_floats(c, p), 2 * c * p.splits
            )
            self.assertEqual(p.tiles, -(-c // spec.tile_channels))
        self.assertEqual(
            bn.batchnorm2d_nhwc_plans(spec, "fused", 32, 8, 4, 4), ()
        )  # C not admitted
        # A fused plan: >= 4 tiles, or few enough rows; a large few-tile tensor has none.
        self.assertTrue(bn.batchnorm2d_nhwc_plans(spec, "fused", 4, 64, 4, 4))
        self.assertEqual(bn.batchnorm2d_nhwc_plans(spec, "fused", 32, 64, 16, 16), ())
        big = bn.BatchNorm2DNhwcSpec(mode="train", tx=4, vec=1)
        self.assertEqual(
            len(bn.batchnorm2d_nhwc_plans(big, "fused", 32, 64, 16, 16)), 1
        )  # 16 tiles

    def test_inference_has_no_split_variant(self):
        spec = bn.BatchNorm2DNhwcSpec(mode="infer")
        self.assertEqual(bn.batchnorm2d_nhwc_plans(spec, "split", 32, 64, 16, 16), ())
        self.assertTrue(bn.batchnorm2d_nhwc_plans(spec, "infer", 32, 64, 16, 16))

    def test_candidate_plans_per_row_class(self):
        for mode in ("infer", "train", "bwd"):
            cands = dsp.dynamic_batchnorm_nhwc_candidates(mode)
            big = sum(len(c.plans(32, 256, 28, 28, "f16", ARCH)) for c in cands)
            self.assertGreater(big, 0, mode)
            # f32 NHWC is served too (vec <= 4)
            self.assertGreater(
                sum(len(c.plans(32, 256, 28, 28, "f32", ARCH)) for c in cands), 0, mode
            )
            # Only vec=1 geometries admit C = 4 with a one-channel-wide tile.
            for c in cands:
                if c.vec > 1:
                    self.assertEqual(c.plans(1, 4, 2, 2, "f16", ARCH), (), c.name)
            self.assertGreater(
                sum(len(c.plans(1, 4, 2, 2, "f16", ARCH)) for c in cands), 0, mode
            )

    def test_odd_channels_and_tiny_rows_have_plans(self):
        for mode in ("infer", "train", "bwd"):
            cands = dsp.dynamic_batchnorm_nhwc_candidates(mode)
            for dtype in ("f16", "bf16", "f32"):
                for n, c, h, w in (
                    (2, 3, 1, 1),
                    (1, 1, 1, 1),
                    (2, 5, 1, 1),
                    (1, 7, 3, 3),
                    (3, 17, 2, 2),
                    (1, 512, 1, 2),
                    (8, 3, 56, 56),
                    (2, 1, 64, 64),
                    (4, 5, 112, 112),
                ):
                    got = sum(len(cd.plans(n, c, h, w, dtype, ARCH)) for cd in cands)
                    self.assertGreater(got, 0, (mode, dtype, n, c, h, w))

    def test_f32_only_candidates_refuse_16_bit(self):
        for cand in dsp.dynamic_batchnorm_nhwc_candidates("infer"):
            if cand.f32_only:
                self.assertEqual(cand.plans(32, 256, 28, 28, "f16", ARCH), ())
                self.assertTrue(cand.plans(32, 256, 28, 28, "f32", ARCH))

    def test_kernel_names_per_kind(self):
        spec = bn.BatchNorm2DNhwcSpec(mode="train")
        names = {spec.kernel_name(k) for k in ("fused", "reduce", "apply")}
        self.assertEqual(len(names), 3)
        self.assertNotEqual(
            spec.kernel_name("fused"),
            bn.BatchNorm2DNhwcSpec(mode="bwd").kernel_name("fused"),
        )


class TestMcw(unittest.TestCase):
    def test_validity_and_register_budget(self):
        S = bn.BatchNorm2DMcwSpec
        self.assertTrue(bn.is_valid_mcw_spec(S(), ARCH)[0])
        self.assertFalse(bn.is_valid_mcw_spec(S(waves=3), ARCH)[0])
        self.assertFalse(bn.is_valid_mcw_spec(S(cpw=3), ARCH)[0])
        self.assertFalse(bn.is_valid_mcw_spec(S(mode="x"), ARCH)[0])
        self.assertFalse(bn.is_valid_mcw_spec(S(npw=128, slots=16, vec=8), ARCH)[0])
        self.assertFalse(bn.is_valid_mcw_spec(S(vec=8, dtype="f32"), ARCH)[0])
        # backward keeps x and dy per element: twice the registers of training
        self.assertEqual(
            S(mode="bwd", npw=4, slots=2).regs, 2 * S(mode="train", npw=4, slots=2).regs
        )

    def test_admission_matches_geometry(self):
        spec = bn.BatchNorm2DMcwSpec(waves=4, cpw=2, npw=8, slots=2, vec=4)
        self.assertEqual(spec.lpc, 32)
        hw = 4 * spec.lpc * 2  # vec * lpc * slots
        self.assertTrue(bn.mcw_admits(spec, 32, 8, 1, hw)[0])
        self.assertTrue(bn.mcw_admits(spec, 31, 8, 1, hw - 4)[0])  # ragged n and hw
        self.assertFalse(bn.mcw_admits(spec, 16, 8, 1, hw)[0])  # npw would be 4
        self.assertFalse(bn.mcw_admits(spec, 32, 7, 1, hw)[0])  # C % cpw
        self.assertFalse(bn.mcw_admits(spec, 32, 8, 1, hw + 2)[0])  # hw % vec
        self.assertFalse(
            bn.mcw_admits(spec, 32, 8, 1, 4 * spec.lpc * 8)[0]
        )  # slots would be 8
        self.assertFalse(
            bn.mcw_admits(bn.BatchNorm2DMcwSpec(waves=16, npw=1), 4, 8, 1, 64)[0]
        )

    def test_grid_and_name(self):
        spec = bn.BatchNorm2DMcwSpec(waves=2, cpw=4)
        self.assertEqual(bn.batchnorm2d_mcw_grid(64, spec), (16, 1, 1))
        self.assertEqual(spec.block_size, 128)
        names = {
            bn.BatchNorm2DMcwSpec(mode=m, dtype=d).kernel_name()
            for m in ("train", "bwd")
            for d in ("f16", "bf16", "f32")
        }
        self.assertEqual(len(names), 6)

    def test_shipped_candidates_admit_their_own_geometry(self):
        for mode in ("train", "bwd"):
            for dtype in ("fp16", "bf16", "fp32"):
                d = {"fp16": "f16", "fp32": "f32"}.get(dtype, dtype)
                for cand in dsp.shipped_batchnorm_mcw_candidates(mode, dtype):
                    spec = cand.spec(d, ARCH)
                    shape = (
                        cand.waves * cand.npw,
                        2 * cand.cpw,
                        1,
                        cand.vec * spec.lpc * cand.slots,
                    )
                    self.assertTrue(cand.admits(*shape, d, ARCH), (cand.name, d))

    def test_row_class_enumeration(self):
        # a small NCHW row is covered by several shipped candidates, a huge one by none
        first = dsp.shipped_batchnorm_mcw_candidates("train", "fp16")[0]
        spec = first.spec("f16", ARCH)
        shape = (
            first.waves * first.npw,
            2 * first.cpw,
            1,
            first.vec * spec.lpc * first.slots,
        )
        cands = [
            c
            for c in dsp.shipped_batchnorm_mcw_candidates("train", "fp16")
            if c.admits(*shape, "f16", ARCH)
        ]
        self.assertIn(first, cands)
        self.assertFalse(
            [
                c
                for c in dsp.shipped_batchnorm_mcw_candidates("train", "fp16")
                if c.admits(64, 64, 112, 112, "f16", ARCH)
            ]
        )


class TestReadOnce(unittest.TestCase):
    CAP = 2048  # nominal co-resident CTAs

    def test_spec_validity(self):
        S = ro.BatchNorm2DRoSpec
        self.assertTrue(ro.is_valid_ro_spec(S(), ARCH)[0])
        self.assertTrue(ro.is_valid_ro_spec(S(dtype="f32", vec=4), ARCH)[0])
        self.assertFalse(ro.is_valid_ro_spec(S(dtype="f32", vec=8), ARCH)[0])
        self.assertFalse(ro.is_valid_ro_spec(S(block_size=100), ARCH)[0])
        self.assertFalse(ro.is_valid_ro_spec(S(dtype="fp8"), ARCH)[0])
        self.assertFalse(ro.is_valid_ro_spec(S(regs=0), ARCH)[0])

    def test_kernel_names_separate_train_and_backward(self):
        spec = ro.BatchNorm2DRoSpec()
        self.assertNotEqual(spec.kernel_name("train"), spec.kernel_name("bwd"))

    def test_plan_is_co_resident_and_whole_groups(self):
        spec = ro.BatchNorm2DRoSpec(block_size=256, vec=8, regs=32)
        plan = ro.batchnorm2d_ro_plan(
            spec, 32, 64, 56, 56, sn_req=2, sh_req=4, max_resident=self.CAP
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.grid % plan.splits, 0)
        self.assertLessEqual(plan.grid, self.CAP)
        self.assertLessEqual(plan.grid, 64 * plan.splits)
        self.assertLessEqual(plan.n_chunk * plan.hw_chunk, spec.cap_elems)
        # no whole group fits: refused rather than launched
        self.assertIsNone(
            ro.batchnorm2d_ro_plan(
                spec, 32, 64, 56, 56, sn_req=2, sh_req=4, max_resident=plan.splits - 1
            )
        )
        # the tile must fit the register budget
        small = ro.BatchNorm2DRoSpec(block_size=256, vec=8, regs=2)
        self.assertIsNone(
            ro.batchnorm2d_ro_plan(
                small, 32, 64, 56, 56, sn_req=1, sh_req=1, max_resident=self.CAP
            )
        )
        # H*W must be a multiple of vec
        self.assertIsNone(
            ro.batchnorm2d_ro_plan(
                spec, 32, 64, 7, 7, sn_req=2, sh_req=2, max_resident=self.CAP
            )
        )

    def test_sync_buffer_size_scales_with_channels(self):
        self.assertEqual(
            ro.batchnorm2d_ro_sync_ints(2 * 64), 2 * ro.batchnorm2d_ro_sync_ints(64)
        )

    def _plans(self, cand, dtype, n, c, h, w, rule=True):
        return cand.plans(dtype, n, c, h, w, self.CAP, rule=rule)

    def test_admission_rule_split_window(self):
        cand = dsp.BatchNormRoCandidate(256, 8, 32, False)
        plans = self._plans(cand, "fp16", 32, 64, 56, 56)
        self.assertTrue(plans)
        for p in plans:
            self.assertTrue(dsp.RO_MIN_SPLIT <= p.sn * p.sh <= dsp.RO_MAX_SPLIT, p)
        full = self._plans(cand, "fp16", 32, 64, 56, 56, rule=False)
        self.assertGreater(len(full), len(plans))
        self.assertTrue(set(plans) <= set(full))

    def test_admission_rule_size_floor(self):
        cand = dsp.BatchNormRoCandidate(256, 8, 32, False)
        # 7.8 MB of f16 is below the 8 MB floor; 8.4 MB is above it
        below = (4, 64, 125, 120)  # 7_680_000 B
        above = (4, 64, 128, 128)  # 8_388_608 B
        self.assertLess(2 * below[0] * below[1] * below[2] * below[3], dsp.RO_MIN_BYTES)
        self.assertGreaterEqual(
            2 * above[0] * above[1] * above[2] * above[3], dsp.RO_MIN_BYTES
        )
        self.assertEqual(self._plans(cand, "fp16", *below), [])
        self.assertTrue(self._plans(cand, "fp16", *above))
        # the sweep space (rule off) still has the small tensor
        self.assertTrue(self._plans(cand, "fp16", *below, rule=False))

    def test_admission_rule_dtypes(self):
        cand = dsp.BatchNormRoCandidate(256, 4, 32, False)
        # bf16 is sized like f16 by the rule (2 bytes per element)
        self.assertTrue(self._plans(cand, "bf16", 32, 64, 56, 56))
        self.assertTrue(
            self._plans(
                dsp.BatchNormRoCandidate(256, 8, 32, False), "fp16", 32, 64, 56, 56
            )
        )
        f32 = dsp.BatchNormRoCandidate(256, 4, 32, False)
        self.assertTrue(self._plans(f32, "fp32", 16, 64, 56, 56))  # 12.8 MB of f32

    def test_candidate_set_per_dtype(self):
        for backward in (False, True):
            f16 = dsp.dynamic_batchnorm_ro_candidates(backward, "f16")
            f32 = dsp.dynamic_batchnorm_ro_candidates(backward, "f32")
            self.assertEqual(len(f16), len(dsp.RO_BLOCKS) * 2 * len(dsp.RO_REGS))
            self.assertEqual({c.vec for c in f16}, {8, 4})
            self.assertEqual({c.vec for c in f32}, {4, 2})
            self.assertTrue(all(c.backward == backward for c in f16 + f32))


class TestI32IndexGuards(unittest.TestCase):
    """Every admit function refuses a shape whose element count plus the margin its
    loops may index past the end reaches 2**31 and admits one element less."""

    LIMIT = 1 << 31

    def test_helper_boundary(self):
        self.assertFalse(bn.i32_index_fits(self.LIMIT))
        self.assertTrue(bn.i32_index_fits(self.LIMIT - 1))
        self.assertFalse(bn.i32_index_fits(self.LIMIT - 16, 16))
        self.assertTrue(bn.i32_index_fits(self.LIMIT - 17, 16))

    def test_flat_infer(self):
        spec = bn.BatchNorm2DFlatInferSpec(vec=1, unroll=1)
        margin = spec.tile_elems
        refused = bn.flat_infer_admits(spec, 1, 1, 1, self.LIMIT - margin)
        self.assertFalse(refused[0])
        self.assertIn("i32", refused[1])
        self.assertEqual(
            bn.flat_infer_admits(spec, 1, 1, 1, self.LIMIT - 1 - margin), (True, "")
        )

    def test_nhwc(self):
        spec = bn.BatchNorm2DNhwcSpec(vec=1, tx=1, unroll=1)
        margin = spec.block_size * spec.vec * spec.unroll
        refused = bn.nhwc_admits(spec, self.LIMIT - margin, 1, 1, 1)
        self.assertFalse(refused[0])
        self.assertIn("i32", refused[1])
        self.assertEqual(
            bn.nhwc_admits(spec, self.LIMIT - 1 - margin, 1, 1, 1), (True, "")
        )

    def test_mcw(self):
        def admit(total):
            spec = bn.BatchNorm2DMcwSpec(vec=1, waves=1, npw=1)
            slots = bn._ceil_pow2(-(-total // spec.lpc))
            spec = bn.BatchNorm2DMcwSpec(vec=1, waves=1, npw=1, slots=slots)
            return bn.mcw_admits(spec, 1, 1, 1, total), spec.block_size

        margin = admit(1)[1]
        refused, _ = admit(self.LIMIT - margin)
        admitted, _ = admit(self.LIMIT - 1 - margin)
        self.assertFalse(refused[0])
        self.assertIn("i32", refused[1])
        self.assertEqual(admitted, (True, ""))

    def test_read_once_plan(self):
        spec = ro.BatchNorm2DRoSpec(vec=1)

        def plan(c):
            return ro.batchnorm2d_ro_plan(
                spec, 1, c, 1, 1, sn_req=1, sh_req=1, max_resident=256
            )

        self.assertIsNone(plan(self.LIMIT))
        self.assertIsNotNone(plan(self.LIMIT - 1))

    def test_dispatch_request(self):
        def errors(w):
            return dsp._request_errors(_req(1, 1, 1, w))

        self.assertTrue(any("2**31" in e for e in errors(self.LIMIT)))
        self.assertEqual(errors(self.LIMIT - 1), [])


class TestFlatInferF32(unittest.TestCase):
    """The flat inference kernels also serve fp32 (vector widths up to 16 bytes)."""

    def test_f32_validity(self):
        S = bn.BatchNorm2DFlatInferSpec
        for vec in (1, 2, 4):
            self.assertTrue(
                bn.is_valid_flat_infer_spec(S(dtype="f32", vec=vec), ARCH)[0], vec
            )
        self.assertFalse(bn.is_valid_flat_infer_spec(S(dtype="f32", vec=8), ARCH)[0])
        # f32 x with a narrower Y stays refused (same rule as every other kind)
        self.assertFalse(
            bn.is_valid_flat_infer_spec(S(dtype="f32", vec=4, out_dtype="f16"), ARCH)[0]
        )

    def test_f32_rows_enumerate_flat_candidates(self):
        req = _req(8, 64, 160, 160, training=False, dtype="fp32")
        got = [c for c in dsp.flat_infer_batchnorm_candidates() if c.admits(req)[0]]
        self.assertTrue(got)
        # hw 25600 divides every vec: 3 widths x 3 unrolls x 4 blocks, all aligned
        self.assertEqual(len(got), 36)
        self.assertTrue(all("_v8_" not in c.spec_id for c in got))
        odd = _req(8, 64, 7, 7, training=False, dtype="fp32")
        got = [c for c in dsp.flat_infer_batchnorm_candidates() if c.admits(odd)[0]]
        self.assertTrue([c for c in got if not c.spec_id.endswith("_al")])

    def test_f32_flat_kernels_build_and_never_share_a_binary_with_f16(self):
        names = set()
        for vec, aligned in ((1, True), (2, True), (4, True), (2, False), (4, False)):
            for dtype in ("f16", "f32"):
                spec = (
                    bn.BatchNorm2DFlatInferSpec(dtype=dtype, vec=vec, aligned=aligned)
                    if not (dtype == "f16" and vec == 1 and not aligned)
                    else None
                )
                if spec is None:
                    continue
                verify_or_raise(bn.build_batchnorm2d_flat_infer(spec))
                names.add(spec.kernel_name())
        self.assertEqual(len(names), 10)


class TestFusedBackward(unittest.TestCase):
    """Backward without saved statistics in ONE launch: the loop kernel computes
    the channel statistics itself (``recompute_stats``), the register-cached kernel
    (``reg_chunks``) keeps the channel in registers and reads it once."""

    def _req(self, n=16, c=40, h=28, w=28, dtype="fp16", saved=False):
        return _req(n, c, h, w, backward=True, saved=saved, dtype=dtype)

    def test_set_sizes_and_unique_names(self):
        rs = dsp.dynamic_batchnorm_bwd_recompute_candidates()
        self.assertEqual(len(rs), 5)  # shipped subset of the loop kernels
        rs_c = dsp.dynamic_batchnorm_bwd_cached_candidates(True)
        sv_c = dsp.dynamic_batchnorm_bwd_cached_candidates(False)
        self.assertEqual((len(rs_c), len(sv_c)), (24, 19))  # shipped subsets
        every = [
            c
            for grp in (rs, rs_c, sv_c, dsp.dynamic_batchnorm_bwd_candidates())
            for c in grp
        ]
        names = [c.name for c in every]
        self.assertEqual(len(names), len(set(names)))
        kernels = [
            c.select_spec(self._req(dtype="fp16")).kernel_name()
            for c in every
            if c.admits(
                self._req(
                    dtype="fp16",
                    saved=c in sv_c or c in dsp.dynamic_batchnorm_bwd_candidates(),
                )
            )[0]
        ]
        self.assertEqual(len(kernels), len(set(kernels)))

    def test_requests_select_the_right_form(self):
        rs = dsp.dynamic_batchnorm_bwd_recompute_candidates()[0]
        self.assertTrue(rs.admits(self._req(saved=False))[0])
        self.assertFalse(rs.admits(self._req(saved=True))[0])
        # the two-launch stats-twin lookup never returns a fused candidate
        for c in dsp.dynamic_batchnorm_bwd_recompute_candidates():
            self.assertNotIn("batchnorm_bwd_dyn_", c.name)

    def test_fused_plan_has_no_statistics_pass(self):
        for dtype in ("fp16", "bf16", "fp32"):
            for cand in (
                dsp.dynamic_batchnorm_bwd_recompute_candidates()
                + dsp.dynamic_batchnorm_bwd_cached_candidates(True)
            )[::7]:
                plan = dsp.bwd_recompute_plan(cand, 64, dtype=dtype)
                self.assertIsNone(plan.stats_candidate)
                self.assertEqual((plan.stats_launches, plan.bwd_launches), (0, 1))
                self.assertEqual(
                    (plan.launches, plan.workspace_floats, plan.sync_ints), (1, 0, 0)
                )

    def test_kernel_arguments(self):
        for kw in ({}, {"reg_chunks": 4, "vec": 8}):
            spec = bn.BatchNorm2DBwdSpec(recompute_stats=True, **kw)
            k = bn.build_batchnorm2d_bwd_dynamic(spec)
            verify_or_raise(k)
            self.assertEqual(
                [p.name for p in k.params],
                [
                    "X",
                    "dY",
                    "Scale",
                    "dX",
                    "dScale",
                    "dBias",
                    "N",
                    "C",
                    "H",
                    "W",
                    "eps",
                ],
            )
            saved = bn.build_batchnorm2d_bwd_dynamic(
                dataclasses.replace(spec, recompute_stats=False)
            )
            self.assertEqual(
                [p.name for p in saved.params],
                [
                    "X",
                    "dY",
                    "Scale",
                    "Mean",
                    "InvStd",
                    "dX",
                    "dScale",
                    "dBias",
                    "N",
                    "C",
                    "H",
                    "W",
                ],
            )
            self.assertNotEqual(
                spec.kernel_name(),
                dataclasses.replace(spec, recompute_stats=False).kernel_name(),
            )

    def test_cached_validity_and_admission(self):
        S = bn.BatchNorm2DBwdSpec
        ok = S(block_size=512, vec=8, reg_chunks=4)
        self.assertTrue(bn.is_valid_bwd_spec(ok, ARCH)[0])
        for bad in (
            S(reg_chunks=5),
            S(reg_chunks=2, n_groups=2),
            S(reg_chunks=2, channels_per_block=2),
            S(dtype="f32", vec=8, reg_chunks=2),
            S(block_size=100, reg_chunks=2),
        ):
            self.assertFalse(bn.is_valid_bwd_spec(bad, ARCH)[0], bad)
        # vec 1 is a cached-only width
        self.assertTrue(bn.is_valid_bwd_spec(S(vec=1, reg_chunks=2), ARCH)[0])
        self.assertFalse(bn.is_valid_bwd_spec(S(vec=1), ARCH)[0])
        # 16 * 28 * 28 = 12544 elements per channel <= 4 * 512 * 8 = 16384
        self.assertTrue(bn.bwd_cached_admits(ok, 16, 40, 28, 28)[0])
        self.assertFalse(
            bn.bwd_cached_admits(ok, 32, 40, 28, 28)[0]
        )  # does not fit the registers
        self.assertFalse(bn.bwd_cached_admits(ok, 16, 40, 17, 17)[0])  # 289 % 8 != 0
        self.assertTrue(
            bn.bwd_cached_admits(
                S(vec=1, block_size=512, reg_chunks=16), 16, 40, 17, 17
            )[0]
        )
        # the candidate applies the same admission
        cand = [
            c
            for c in dsp.dynamic_batchnorm_bwd_cached_candidates(True)
            if c.spec_id == "batchnorm_bwd_rs_dyn_b512_v8_k4_fr"
        ][0]
        self.assertTrue(cand.admits(self._req(16, 40, 28, 28))[0])
        self.assertFalse(cand.admits(self._req(16, 40, 17, 17))[0])
        self.assertFalse(cand.admits(self._req(32, 40, 28, 28))[0])

    def test_cached_kernels_build_for_every_dtype_and_form(self):
        for dtype in ("f16", "bf16", "f32"):
            for rs in (False, True):
                for fr in (False, True):
                    for vec in (1, 2, 4):
                        for out in ("", "f32"):
                            if dtype == "f32" and out:
                                continue
                            spec = bn.BatchNorm2DBwdSpec(
                                dtype=dtype, vec=vec, block_size=256, fast_reduce=fr,
                                recompute_stats=rs, reg_chunks=2, out_dtype=out,
                            )  # fmt: skip
                            verify_or_raise(bn.build_batchnorm2d_bwd_dynamic(spec))


class TestTrainCached(unittest.TestCase):
    """Register-cached single-pass training forward (``reg_chunks``): one CTA per channel,
    the channel's chunks of X in registers, one reduction round, Y written from the
    registers. Same kernel arguments as the dynamic training kernel."""

    def _req(self, n=16, c=64, h=28, w=28, dtype="fp16", **kw):
        kw.setdefault("training", True)
        return _req(n, c, h, w, dtype=dtype, **kw)

    def test_names_are_unique_and_do_not_collide_with_the_loop_kernels(self):
        cached = dsp.dynamic_batchnorm_train_cached_candidates()
        self.assertEqual(len(cached), 40)  # shipped subset of the geometries
        names = [c.name for c in cached]
        self.assertEqual(len(names), len(set(names)))
        loop = {c.name for c in dsp.dynamic_batchnorm_candidates()}
        self.assertFalse(loop & set(names))
        kernels = set()
        for dtype in ("fp16", "bf16", "fp32"):
            for out in ("", "f32"):
                if dtype == "fp32" and out:
                    continue
                req = self._req(4, 8, 8, 8, dtype=dtype, out_dtype=out)
                for c in cached:
                    if c.admits(req)[0]:
                        k = c.select_spec(req).kernel_name()
                        self.assertNotIn(k, kernels)
                        kernels.add(k)
        self.assertTrue(all("_k" in k and "train" in k for k in kernels))

    def test_validity(self):
        S = bn.BatchNorm2DSpec
        ok = S(n=1, c=1, h=1, w=1, block_size=512, vec=8, dynamic=True, reg_chunks=4)
        self.assertTrue(bn.is_valid_spec(ok, ARCH)[0])
        for bad in (
            dataclasses.replace(ok, reg_chunks=5),
            dataclasses.replace(ok, dynamic=False),
            dataclasses.replace(ok, training=False),
            dataclasses.replace(ok, n_groups=2),
            dataclasses.replace(ok, channels_per_block=2),
            dataclasses.replace(ok, block_size=100),
            dataclasses.replace(ok, dtype="f32", vec=8),
        ):
            self.assertFalse(bn.is_valid_spec(bad, ARCH)[0], bad)
        # vec 1 is accepted by the cached kernel only
        self.assertTrue(bn.is_valid_spec(dataclasses.replace(ok, vec=1), ARCH)[0])
        self.assertFalse(
            bn.is_valid_spec(
                S(n=1, c=1, h=1, w=1, block_size=512, vec=1, dynamic=True), ARCH
            )[0]
        )

    def test_runtime_admission(self):
        spec = bn.BatchNorm2DSpec(
            n=1, c=1, h=1, w=1, block_size=512, vec=8, dynamic=True, reg_chunks=4
        )
        # 16 * 28 * 28 = 12544 elements per channel <= 4 * 512 * 8 = 16384
        self.assertTrue(bn.train_cached_admits(spec, 16, 64, 28, 28)[0])
        self.assertFalse(bn.train_cached_admits(spec, 32, 64, 28, 28)[0])  # no fit
        self.assertFalse(bn.train_cached_admits(spec, 16, 64, 17, 17)[0])  # 289 % 8
        self.assertFalse(
            bn.train_cached_admits(spec, 1 << 15, 1 << 14, 28, 28)[0]
        )  # i32 range
        cand = [
            c
            for c in dsp.dynamic_batchnorm_train_cached_candidates()
            if c.spec_id == "batchnorm_dyn_b512_v8_k4_fr"
        ][0]
        self.assertTrue(cand.admits(self._req())[0])
        self.assertFalse(cand.admits(self._req(32, 64, 28, 28))[0])
        self.assertFalse(cand.admits(self._req(16, 64, 17, 17))[0])
        # forward training only
        self.assertFalse(cand.admits(self._req(training=False))[0])
        self.assertFalse(cand.admits(self._req(backward=True))[0])

    def test_ragged_admits_an_hw_that_is_not_a_multiple_of_vec(self):
        S = bn.BatchNorm2DSpec
        base = S(n=1, c=1, h=1, w=1, block_size=512, vec=8, dynamic=True, reg_chunks=4)
        rg = dataclasses.replace(base, ragged=True)
        self.assertTrue(bn.is_valid_spec(rg, ARCH)[0])
        self.assertNotEqual(base.kernel_name(), rg.kernel_name())
        # ragged is a cached-kernel option and needs a vector width
        self.assertFalse(
            bn.is_valid_spec(dataclasses.replace(rg, reg_chunks=0), ARCH)[0]
        )
        self.assertFalse(bn.train_cached_admits(base, 16, 64, 17, 17)[0])  # 289 % 8
        # 16 * ceil(289 / 8) = 592 chunks <= 4 * 512
        self.assertTrue(bn.train_cached_admits(rg, 16, 64, 17, 17)[0])
        self.assertFalse(bn.train_cached_admits(rg, 64, 64, 17, 17)[0])  # no fit
        self.assertFalse(bn.train_cached_admits(rg, 16, 64, 1, 7)[0])  # H*W < vec
        self.assertFalse(
            bn.train_cached_admits(dataclasses.replace(rg, vec=1), 16, 64, 17, 17)[0]
        )
        # exact multiples are served by both forms and need the same number of chunks
        self.assertTrue(bn.train_cached_admits(rg, 16, 64, 28, 28)[0])
        shipped = [
            c
            for c in dsp.dynamic_batchnorm_train_cached_candidates()
            if "_rg" in c.spec_id
        ]
        self.assertTrue(shipped)
        for c in shipped:
            self.assertFalse(c.admits(self._req(16, 64, 1, 1))[0], c.name)
            self.assertTrue(
                any(
                    r.admits(self._req(n, 64, 17, 17))[0]
                    for r in shipped
                    for n in (1, 2, 4, 8, 16)
                )
            )

    def test_ragged_kernels_build_for_every_dtype(self):
        loop = bn.build_batchnorm2d(
            bn.BatchNorm2DSpec(n=1, c=1, h=1, w=1, block_size=256, vec=4, dynamic=True)
        )
        for dtype in ("f16", "bf16", "f32"):
            for out in ("", "f32"):
                if dtype == "f32" and out:
                    continue
                for vec in (2, 4) if dtype == "f32" else (2, 4, 8):
                    spec = bn.BatchNorm2DSpec(
                        n=1, c=1, h=1, w=1, block_size=256, vec=vec, dtype=dtype,
                        out_dtype=out, fast_reduce=True, dynamic=True,
                        reg_chunks=2, ragged=True,
                    )  # fmt: skip
                    k = bn.build_batchnorm2d(spec)
                    verify_or_raise(k)
                    self.assertEqual(
                        [p.name for p in k.params], [p.name for p in loop.params]
                    )

    def test_kernel_arguments_match_the_dynamic_training_kernel(self):
        loop = bn.build_batchnorm2d(
            bn.BatchNorm2DSpec(n=1, c=1, h=1, w=1, block_size=256, vec=4, dynamic=True)
        )
        for dtype in ("f16", "bf16", "f32"):
            for out in ("", "f32"):
                if dtype == "f32" and out:
                    continue
                for fr in (False, True):
                    for vec in (1, 2, 4):
                        spec = bn.BatchNorm2DSpec(
                            n=1, c=1, h=1, w=1, block_size=256, vec=vec,
                            dtype=dtype, out_dtype=out, fast_reduce=fr,
                            dynamic=True, reg_chunks=2,
                        )  # fmt: skip
                        k = bn.build_batchnorm2d(spec)
                        verify_or_raise(k)
                        self.assertEqual(
                            [p.name for p in k.params], [p.name for p in loop.params]
                        )
                        self.assertEqual(
                            bn.batchnorm2d_signature(spec),
                            bn.batchnorm2d_signature(
                                dataclasses.replace(spec, reg_chunks=0)
                            ),
                        )


class TestRaggedBackward(unittest.TestCase):
    """Register-cached backward for an ``H*W`` that is not a multiple of ``vec``."""

    def _req(self, n=16, c=40, h=35, w=35, saved=True):
        return _req(n, c, h, w, backward=True, saved=saved, dtype="fp16")

    def test_validity_and_admission(self):
        S = bn.BatchNorm2DBwdSpec
        base = S(block_size=512, vec=8, reg_chunks=4)
        rg = dataclasses.replace(base, ragged=True)
        self.assertTrue(bn.is_valid_bwd_spec(rg, ARCH)[0])
        self.assertNotEqual(base.kernel_name(), rg.kernel_name())
        self.assertFalse(
            bn.is_valid_bwd_spec(S(block_size=512, vec=8, ragged=True), ARCH)[0]
        )
        self.assertFalse(bn.bwd_cached_admits(base, 8, 40, 35, 35)[0])  # 1225 % 8
        # 8 * ceil(1225 / 8) = 1232 chunks <= 4 * 512
        self.assertTrue(bn.bwd_cached_admits(rg, 8, 40, 35, 35)[0])
        self.assertFalse(bn.bwd_cached_admits(rg, 16, 40, 35, 35)[0])  # no fit
        self.assertFalse(bn.bwd_cached_admits(rg, 8, 40, 1, 7)[0])  # H*W < vec
        self.assertFalse(
            bn.bwd_cached_admits(dataclasses.replace(rg, vec=1), 8, 40, 35, 35)[0]
        )

    def test_candidates_are_unique_and_admit_the_odd_shape(self):
        # the fused-statistics form ships a subset, the saved-statistics form ships none
        self.assertEqual(len(dsp.dynamic_batchnorm_bwd_ragged_candidates(True)), 5)
        self.assertEqual(dsp.dynamic_batchnorm_bwd_ragged_candidates(False), ())
        for rs in (False, True):
            cands = dsp.dynamic_batchnorm_bwd_ragged_candidates(rs, all_geometries=True)
            names = [c.name for c in cands]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all("_rg" in c.spec_id for c in cands))
            req = self._req(4, 40, 35, 35, saved=not rs)
            self.assertTrue(any(c.admits(req)[0] for c in cands))
        shipped = dsp.dynamic_batchnorm_bwd_ragged_candidates(True)
        self.assertTrue(
            any(c.admits(self._req(16, 512, 25, 25, saved=False))[0] for c in shipped)
        )

    def test_kernels_build_for_every_dtype_and_form(self):
        for dtype in ("f16", "bf16", "f32"):
            for rs in (False, True):
                for vec in (2, 4):
                    spec = bn.BatchNorm2DBwdSpec(
                        dtype=dtype, vec=vec, block_size=256, fast_reduce=True,
                        recompute_stats=rs, reg_chunks=2, ragged=True,
                    )  # fmt: skip
                    verify_or_raise(bn.build_batchnorm2d_bwd_dynamic(spec))


class TestShippedKernelsBuild(unittest.TestCase):
    """Every kind x dtype builds IR the verifier accepts (no compiler involved)."""

    def _verify(self, kernel):
        verify_or_raise(kernel)

    def test_dynamic_forward_and_flat(self):
        for dtype in ("f16", "bf16", "f32"):
            for training in (True, False):
                spec = bn.BatchNorm2DSpec(
                    n=1, c=1, h=1, w=1, dtype=dtype, vec=4, dynamic=True, training=training,
                )  # fmt: skip
                self._verify(bn.build_batchnorm2d(spec))
        for dtype in ("f16", "bf16"):
            for aligned, vec in ((True, 8), (False, 4)):
                self._verify(
                    bn.build_batchnorm2d_flat_infer(
                        bn.BatchNorm2DFlatInferSpec(
                            dtype=dtype, vec=vec, aligned=aligned
                        )
                    )
                )

    def test_split_and_backward(self):
        for dtype in ("f16", "bf16", "f32"):
            vec = 4
            for cls, red, app in (
                (
                    bn.BatchNorm2DSplitDynSpec,
                    bn.build_batchnorm2d_split_dyn_reduce,
                    bn.build_batchnorm2d_split_dyn_apply,
                ),
                (
                    bn.BatchNorm2DBwdSplitSpec,
                    bn.build_batchnorm2d_bwd_split_reduce,
                    bn.build_batchnorm2d_bwd_split_apply,
                ),
            ):
                for fr in (False, True):
                    spec = cls(block_size=128, vec=vec, dtype=dtype, fast_reduce=fr)
                    self._verify(red(spec))
                    self._verify(app(spec))
            for ng in (1, 4):
                self._verify(
                    bn.build_batchnorm2d_bwd_dynamic(
                        bn.BatchNorm2DBwdSpec(dtype=dtype, vec=vec, n_groups=ng)
                    )
                )

    def test_nhwc(self):
        for dtype in ("f16", "bf16"):
            for mode in ("infer", "train", "bwd"):
                for cand in dsp.dynamic_batchnorm_nhwc_candidates(mode)[:2]:
                    spec = cand.spec(dtype, ARCH)
                    for kind in cand.kinds:
                        self._verify(cand.build(kind, spec, ARCH))

    def test_mcw_shipped(self):
        for mode in ("train", "bwd"):
            for dtype in ("fp16", "bf16", "fp32"):
                d = {"fp16": "f16", "fp32": "f32"}.get(dtype, dtype)
                for cand in dsp.shipped_batchnorm_mcw_candidates(mode, dtype):
                    self._verify(bn.build_batchnorm2d_mcw(cand.spec(d, ARCH)))

    def test_read_once(self):
        for dtype, vec in (("f16", 8), ("bf16", 8), ("f32", 4)):
            spec = ro.BatchNorm2DRoSpec(vec=vec, regs=4, dtype=dtype)
            self._verify(ro.build_batchnorm2d_ro_train(spec))
            self._verify(ro.build_batchnorm2d_ro_bwd(spec))


class TestBwdRecompute(unittest.TestCase):
    """Backward without saved statistics: the statistics pass in front of every
    backward kind is the training twin of the backward candidate, launched with a
    null ``Y``; the backward kernels themselves are not changed."""

    DTYPES = ("fp16", "bf16", "fp32")

    def test_request_fields(self):
        r = _req(2, 8, 4, 4, backward=True)
        self.assertTrue(r.saved)
        self.assertFalse(r.recompute_stats)
        self.assertNotIn("eps", r.normalized())  # eps is not a selection input
        r = _req(2, 8, 4, 4, backward=True, saved=False)
        self.assertTrue(r.recompute_stats)
        self.assertEqual(r.normalized()["eps"], 1e-5)
        self.assertNotEqual(
            r.normalized(),
            _req(2, 8, 4, 4, backward=True, saved=False, eps=1e-3).normalized(),
        )
        self.assertFalse(_req(2, 8, 4, 4, saved=False).recompute_stats)  # forward
        for eps in (0.0, -1e-5, float("nan"), float("inf")):
            self.assertTrue(dsp._request_errors(_req(2, 8, 4, 4, eps=eps)), eps)
        self.assertEqual(dsp._request_errors(_req(2, 8, 4, 4, eps=1e-3)), [])

    def test_stats_floats_are_aligned(self):
        for c in (1, 3, 32, 33, 64, 1000):
            f = dsp.bwd_stats_floats(c)
            self.assertGreaterEqual(f, 2 * c)
            self.assertEqual(f % dsp.BWD_STATS_ALIGN_FLOATS, 0)
            self.assertLess(f - 2 * c, dsp.BWD_STATS_ALIGN_FLOATS)

    def _check(self, plan, cand):
        self.assertIsNotNone(plan)
        self.assertNotEqual(plan.stats_candidate.name, cand.name)
        self.assertEqual(plan.workspace_floats, plan.stats_floats + plan.scratch_floats)
        self.assertEqual(plan.launches, plan.stats_launches + plan.bwd_launches)

    def test_single_launch_backward_candidates(self):
        n_plans = 0
        for dtype in self.DTYPES:
            probe = _req(8, 8, 4, 4, dtype=dtype, backward=True)
            for cand in dsp.dynamic_batchnorm_bwd_candidates():
                plan = dsp.bwd_recompute_plan(cand, 64, dtype=dtype)
                # the twin is served exactly where the backward candidate is
                self.assertEqual(plan is not None, cand.admits(probe)[0], cand.name)
                if plan is None:
                    continue
                n_plans += 1
                twin = plan.stats_candidate
                self.assertIn("_dyn_", twin.name)
                self.assertNotIn("_bwd_", twin.name)
                self.assertEqual((plan.stats_launches, plan.bwd_launches), (1, 1))
                self.assertEqual(plan.scratch_floats, 0)
                self.assertEqual(plan.workspace_floats, dsp.bwd_stats_floats(64))
                # same block / vec / tile geometry
                self.assertEqual(cand.name.replace("_bwd_dyn_", "_dyn_", 1), twin.name)
        self.assertGreater(n_plans, 0)

    def test_split_backward_candidates_and_plans(self):
        seen = 0
        for dtype in self.DTYPES:
            req = _req(8, 64, 56, 56, dtype=dtype, backward=True, saved=False)
            for cand in dsp.dynamic_batchnorm_bwd_split_candidates():
                for plan in cand.plans(req):
                    rp = dsp.bwd_recompute_plan(cand, 64, plan, dtype=dtype)
                    self._check(rp, cand)
                    seen += 1
                    self.assertEqual((rp.stats_launches, rp.bwd_launches), (2, 2))
                    twin = rp.stats_candidate
                    self.assertFalse(twin.backward)
                    self.assertEqual(
                        rp.scratch_floats,
                        max(
                            bn.batchnorm2d_split_dyn_workspace_floats(64, plan),
                            bn.batchnorm2d_bwd_split_workspace_floats(64, plan),
                        ),
                    )
        self.assertGreater(seen, 0)

    def test_nhwc_backward_candidates_and_plans(self):
        seen = 0
        for dtype in ("fp16", "bf16"):
            for cand in dsp.dynamic_batchnorm_nhwc_candidates("bwd"):
                for plan in cand.plans(32, 256, 28, 28, dtype, ARCH):
                    rp = dsp.bwd_recompute_plan(cand, 256, plan, dtype=dtype)
                    self._check(rp, cand)
                    seen += 1
                    self.assertEqual(rp.stats_candidate.mode, "train")
                    self.assertEqual(rp.stats_candidate.variant, cand.variant)
                    self.assertEqual(rp.stats_launches, len(cand.kinds))
                    self.assertEqual(
                        rp.scratch_floats,
                        (
                            bn.batchnorm2d_nhwc_workspace_floats(256, plan)
                            if cand.variant == "split"
                            else 0
                        ),
                    )
        self.assertGreater(seen, 0)

    def test_mcw_backward_candidates(self):
        seen = 0
        for dtype in self.DTYPES:
            d = {"fp16": "f16", "fp32": "f32"}.get(dtype, dtype)
            for cand in dsp.dynamic_batchnorm_mcw_candidates("bwd"):
                if not bn.is_valid_mcw_spec(cand.spec(d, ARCH))[0]:
                    continue
                rp = dsp.bwd_recompute_plan(cand, 64, dtype=dtype)
                self._check(rp, cand)
                seen += 1
                self.assertEqual(rp.stats_candidate.mode, "train")
                self.assertEqual((rp.stats_launches, rp.bwd_launches), (1, 1))
        self.assertGreater(seen, 0)

    def test_read_once_backward_candidates(self):
        for dtype in self.DTYPES:
            for cand in dsp.dynamic_batchnorm_ro_candidates(True, dtype):
                rp = dsp.bwd_recompute_plan(cand, 64, dtype=dtype)
                self._check(rp, cand)
                self.assertFalse(rp.stats_candidate.backward)
                # two barrier regions: statistics pass and backward pass
                self.assertEqual(rp.sync_ints, 2 * ro.batchnorm2d_ro_sync_ints(64))

    def test_non_backward_candidates_are_refused(self):
        with self.assertRaises(ValueError):
            dsp.bwd_recompute_plan(dsp.dynamic_batchnorm_split_candidates()[0], 8)
        with self.assertRaises(ValueError):  # a split backward candidate needs its plan
            dsp.bwd_recompute_plan(dsp.dynamic_batchnorm_bwd_split_candidates()[0], 8)
        with self.assertRaises(ValueError):
            dsp.bwd_recompute_plan(dsp.dynamic_batchnorm_nhwc_candidates("train")[0], 8)
        with self.assertRaises(ValueError):
            dsp.bwd_recompute_plan(dsp.dynamic_batchnorm_ro_candidates(False)[0], 8)
        with self.assertRaises(TypeError):
            dsp.bwd_recompute_plan(object(), 8)

    def test_statistics_kernels_never_share_a_name_with_backward(self):
        names = {}
        for dtype in ("fp16", "bf16"):
            d = {"fp16": "f16"}.get(dtype, dtype)
            for cand in dsp.dynamic_batchnorm_nhwc_candidates("bwd"):
                plans = cand.plans(32, 256, 28, 28, dtype, ARCH)
                if not plans:
                    continue
                rp = dsp.bwd_recompute_plan(cand, 256, plans[0], dtype=dtype)
                self.assertIsNotNone(rp)
                for kd in cand.kinds:
                    names.setdefault(cand.spec(d, ARCH).kernel_name(kd), "bwd")
                for kd in rp.stats_candidate.kinds:
                    nm = rp.stats_candidate.spec(d, ARCH).kernel_name(kd)
                    self.assertNotIn(nm, names)
                    names[nm] = "stats"

    def test_train_kernels_keep_their_signature_with_null_y_support(self):
        # A null Y is a run-time property: the parameter lists are unchanged.
        spec = bn.BatchNorm2DSpec(
            n=1,
            c=1,
            h=1,
            w=1,
            block_size=256,
            vec=4,
            dtype="f16",
            training=True,
            dynamic=True,
        )
        kdef = bn.build_batchnorm2d(spec)
        names = [p.name for p in kdef.params]
        self.assertIn("Y", names)
        self.assertIn("SavedMean", names)


class TestBackwardReference(unittest.TestCase):
    """numpy backward reference: saved statistics used only when BOTH are given."""

    @staticmethod
    def _case(layout_axis=1):
        import numpy as np

        rng = np.random.default_rng(7)
        shape = (4, 6, 5, 3) if layout_axis == 1 else (4, 5, 3, 6)
        x = rng.standard_normal(shape) * 2 + 1
        dy = rng.standard_normal(shape)
        scale = rng.random(6) + 0.5
        return x, dy, scale

    def test_recompute_matches_explicit_statistics(self):
        import numpy as np

        from rocke.numeric.batchnorm_reference import (
            batchnorm_backward_reference as ref,
            batchnorm_batch_statistics as stats,
        )

        for axis in (1, -1):
            x, dy, scale = self._case(axis)
            for eps in (1e-5, 1e-3, 0.1):
                mean, invstd = stats(x, eps=eps, channel_axis=axis)
                explicit = ref(x, dy, scale, mean, invstd, channel_axis=axis)
                got = ref(x, dy, scale, eps=eps, channel_axis=axis)
                for k in ("dx", "dscale", "dbias", "mean", "invstd"):
                    np.testing.assert_allclose(
                        got[k], explicit[k], rtol=1e-12, atol=1e-12
                    )

    def test_one_absent_statistic_recomputes_both(self):
        import numpy as np

        from rocke.numeric.batchnorm_reference import (
            batchnorm_backward_reference as ref,
        )

        x, dy, scale = self._case()
        bogus = np.full(6, 3.0)
        both = ref(x, dy, scale, eps=1e-4)
        only_mean = ref(x, dy, scale, mean=bogus, eps=1e-4)
        only_inv = ref(x, dy, scale, invstd=bogus, eps=1e-4)
        for got in (only_mean, only_inv):
            for k in ("dx", "dscale", "dbias", "mean", "invstd"):
                np.testing.assert_array_equal(got[k], both[k])
        used = ref(x, dy, scale, mean=bogus, invstd=bogus, eps=1e-4)
        self.assertFalse(np.allclose(used["dx"], both["dx"]))

    def test_recomputed_invstd_is_biased_and_includes_eps(self):
        import numpy as np

        from rocke.numeric.batchnorm_reference import (
            batchnorm_batch_statistics as stats,
        )

        x, _, _ = self._case()
        mean, invstd = stats(x, eps=0.25)
        np.testing.assert_allclose(mean, x.mean(axis=(0, 2, 3)))
        np.testing.assert_allclose(
            invstd, 1.0 / np.sqrt(x.var(axis=(0, 2, 3), ddof=0) + 0.25)
        )

    def test_backward_gradients_match_finite_differences(self):
        import numpy as np

        from rocke.numeric.batchnorm_reference import (
            batchnorm_backward_reference as ref,
            batchnorm_forward_reference as fwd,
        )

        rng = np.random.default_rng(3)
        x = rng.standard_normal((3, 4, 2, 2))
        dy = rng.standard_normal(x.shape)
        scale, beta = rng.random(4) + 0.5, rng.random(4)
        eps = 1e-3
        got = ref(x, dy, scale, eps=eps)

        def loss(xx):
            y = fwd(xx, scale, beta, np.zeros(4), np.ones(4), training=True, eps=eps)[
                "y"
            ]
            return float((y * dy).sum())

        h = 1e-6
        for idx in ((0, 0, 0, 0), (2, 3, 1, 1), (1, 2, 0, 1)):
            xp, xm = x.copy(), x.copy()
            xp[idx] += h
            xm[idx] -= h
            self.assertAlmostEqual(
                (loss(xp) - loss(xm)) / (2 * h), got["dx"][idx], places=5
            )


if __name__ == "__main__":
    unittest.main()


class TestMixedOutDtype(unittest.TestCase):
    """f16 / bf16 ``x`` with an f32 ``Y`` (forward) or ``dY`` (backward) stream:
    request validation, naming, dispatch, IR pointer types and the numpy reference."""

    SHAPE = (4, 32, 14, 14)

    @staticmethod
    def _ptr_dtypes(kernel):
        return {
            p.name: p.type.pointee.name
            for p in kernel.params
            if hasattr(p.type, "pointee")
        }

    def _kinds(self, dtype, out):
        """``(kind, [kernel, ...], out_stream_param, kernels_without_it)`` for every
        spec kind with the given ``out_dtype`` ("" = same as ``dtype``)."""
        kw = dict(dtype=dtype, out_dtype=out)
        nhwc = lambda mode: bn.BatchNorm2DNhwcSpec(mode=mode, **kw)  # noqa: E731
        mcw = lambda mode: bn.BatchNorm2DMcwSpec(
            mode=mode, vec=2, npw=8, **kw
        )  # noqa: E731
        yield "dyn_train", [
            bn.build_batchnorm2d(
                bn.BatchNorm2DSpec(n=1, c=1, h=1, w=1, dynamic=True, **kw)
            )
        ], "Y"
        yield "dyn_infer", [
            bn.build_batchnorm2d(
                bn.BatchNorm2DSpec(
                    n=1, c=1, h=1, w=1, dynamic=True, training=False, **kw
                )
            )
        ], "Y"
        yield "static", [
            bn.build_batchnorm2d(bn.BatchNorm2DSpec(n=2, c=4, h=8, w=8, vec=4, **kw))
        ], "Y"
        yield "flat", [
            bn.build_batchnorm2d_flat_infer(bn.BatchNorm2DFlatInferSpec(**kw))
        ], "Y"
        yield "splitdyn_apply", [
            bn.build_batchnorm2d_split_dyn_apply(bn.BatchNorm2DSplitDynSpec(**kw))
        ], "Y"
        yield "bwd", [
            bn.build_batchnorm2d_bwd_dynamic(bn.BatchNorm2DBwdSpec(**kw))
        ], "dY"
        yield "bwd_split", [
            bn.build_batchnorm2d_bwd_split_reduce(bn.BatchNorm2DBwdSplitSpec(**kw)),
            bn.build_batchnorm2d_bwd_split_apply(bn.BatchNorm2DBwdSplitSpec(**kw)),
        ], "dY"
        yield "nhwc_infer", [bn.build_batchnorm2d_nhwc(nhwc("infer"), "infer")], "Y"
        yield "nhwc_train", [
            bn.build_batchnorm2d_nhwc(nhwc("train"), "fused"),
            bn.build_batchnorm2d_nhwc(nhwc("train"), "apply"),
        ], "Y"
        yield "nhwc_bwd", [
            bn.build_batchnorm2d_nhwc(nhwc("bwd"), "fused"),
            bn.build_batchnorm2d_nhwc(nhwc("bwd"), "apply"),
        ], "dY"
        yield "mcw_train", [bn.build_batchnorm2d_mcw(mcw("train"))], "Y"
        yield "mcw_bwd", [bn.build_batchnorm2d_mcw(mcw("bwd"))], "dY"
        yield "ro_train", [
            ro.build_batchnorm2d_ro_train(ro.BatchNorm2DRoSpec(**kw))
        ], "Y"
        yield "ro_bwd", [ro.build_batchnorm2d_ro_bwd(ro.BatchNorm2DRoSpec(**kw))], "dY"

    def test_request_validation(self):
        ok = lambda dt, out: dsp._request_errors(  # noqa: E731
            _req(2, 4, 4, 4, dtype=dt, out_dtype=out)
        )
        for dt in ("fp16", "bf16"):
            self.assertEqual(ok(dt, "fp32"), [])
            self.assertEqual(ok(dt, "f32"), [])
            self.assertEqual(ok(dt, dt), [])
            self.assertEqual(ok(dt, ""), [])
        # f32 x with a narrower stream, f16 <-> bf16 and unknown names are refused
        for dt, out in (
            ("fp32", "fp16"),
            ("fp32", "bf16"),
            ("fp16", "bf16"),
            ("bf16", "fp16"),
            ("fp16", "f64"),
        ):
            self.assertTrue(ok(dt, out), (dt, out))
        self.assertEqual(ok("fp32", "fp32"), [])

    def test_same_dtype_requests_keep_their_cache_keys(self):
        base = _req(2, 4, 4, 4, dtype="fp16").normalized()
        self.assertNotIn("out_dtype", base)
        self.assertEqual(
            _req(2, 4, 4, 4, dtype="fp16", out_dtype="fp16").normalized(), base
        )
        self.assertEqual(
            _req(2, 4, 4, 4, dtype="fp16", out_dtype="f16").normalized(), base
        )
        mixed = _req(2, 4, 4, 4, dtype="fp16", out_dtype="fp32").normalized()
        self.assertEqual(mixed["out_dtype"], "f32")
        self.assertNotEqual(mixed, base)

    def test_f32_x_with_narrow_stream_is_refused_by_every_spec(self):
        for dt in ("f16", "bf16"):
            kw = dict(dtype="f32", out_dtype=dt)
            self.assertFalse(
                bn.is_valid_spec(bn.BatchNorm2DSpec(1, 1, 1, 1, vec=4, **kw))[0]
            )
            self.assertFalse(
                bn.is_valid_flat_infer_spec(bn.BatchNorm2DFlatInferSpec(**kw))[0]
            )
            self.assertFalse(
                bn.is_valid_split_dyn_spec(bn.BatchNorm2DSplitDynSpec(vec=4, **kw))[0]
            )
            self.assertFalse(
                bn.is_valid_split_dyn_spec(bn.BatchNorm2DBwdSplitSpec(vec=4, **kw))[0]
            )
            self.assertFalse(
                bn.is_valid_bwd_spec(bn.BatchNorm2DBwdSpec(vec=4, **kw))[0]
            )
            self.assertFalse(bn.is_valid_nhwc_spec(bn.BatchNorm2DNhwcSpec(**kw))[0])
            self.assertFalse(
                bn.is_valid_mcw_spec(bn.BatchNorm2DMcwSpec(vec=4, **kw))[0]
            )
            self.assertFalse(ro.is_valid_ro_spec(ro.BatchNorm2DRoSpec(vec=4, **kw))[0])
        # f16 with bf16 either way
        self.assertFalse(
            bn.is_valid_bwd_spec(bn.BatchNorm2DBwdSpec(dtype="f16", out_dtype="bf16"))[
                0
            ]
        )
        # the supported mixed form is valid for every kind
        for dt in ("f16", "bf16"):
            kw = dict(dtype=dt, out_dtype="f32")
            self.assertTrue(bn.is_valid_bwd_spec(bn.BatchNorm2DBwdSpec(**kw))[0])
            self.assertTrue(
                bn.is_valid_flat_infer_spec(bn.BatchNorm2DFlatInferSpec(**kw))[0]
            )
            self.assertTrue(ro.is_valid_ro_spec(ro.BatchNorm2DRoSpec(**kw))[0])

    def test_kernel_name_flag_only_for_the_mixed_form(self):
        same = bn.BatchNorm2DBwdSpec(dtype="f16")
        for out in ("", "f16"):
            spec = bn.BatchNorm2DBwdSpec(dtype="f16", out_dtype=out)
            self.assertEqual(spec.kernel_name(), same.kernel_name())
            self.assertNotIn("_of32", spec.kernel_name())
        mixed = bn.BatchNorm2DBwdSpec(dtype="f16", out_dtype="f32")
        self.assertEqual(mixed.kernel_name(), same.kernel_name() + "_of32")
        # a forward statistics-reduce kernel reads no Y: it keeps the same-dtype name
        fr = bn.BatchNorm2DSplitDynSpec(dtype="bf16", out_dtype="f32")
        self.assertEqual(
            fr.kernel_name("reduce"),
            bn.BatchNorm2DSplitDynSpec(dtype="bf16").kernel_name("reduce"),
        )
        self.assertTrue(fr.kernel_name("apply").endswith("_of32"))
        # the backward reduce kernel reads dY: it is flagged
        br = bn.BatchNorm2DBwdSplitSpec(dtype="bf16", out_dtype="f32")
        self.assertTrue(br.kernel_name("reduce").endswith("_of32"))
        nh = bn.BatchNorm2DNhwcSpec(mode="train", dtype="f16", out_dtype="f32")
        self.assertNotIn("_of32", nh.kernel_name("reduce"))
        self.assertIn("_of32", nh.kernel_name("apply"))

    def test_every_kind_builds_with_wide_stream_and_narrow_x(self):
        for dtype in ("f16", "bf16"):
            for kind, kernels, stream in self._kinds(dtype, "f32"):
                for k in kernels:
                    verify_or_raise(k)
                    t = self._ptr_dtypes(k)
                    if stream in t:
                        self.assertEqual(t[stream], "f32", (kind, k.name))
                    self.assertEqual(t["X"], dtype, (kind, k.name))
                    if "dX" in t:
                        self.assertEqual(t["dX"], dtype, (kind, k.name))
                self.assertTrue(
                    any(stream in self._ptr_dtypes(k) for k in kernels), kind
                )

    def test_same_dtype_kernels_are_unchanged_by_an_explicit_same_out_dtype(self):
        for dtype in ("f16", "bf16"):
            base = {
                (kind, k.name): self._ptr_dtypes(k)
                for kind, ks, _ in self._kinds(dtype, "")
                for k in ks
            }
            same = {
                (kind, k.name): self._ptr_dtypes(k)
                for kind, ks, _ in self._kinds(dtype, dtype)
                for k in ks
            }
            self.assertEqual(base, same)
            for (_kind, name), types in base.items():
                self.assertNotIn("_of32", name)
                self.assertEqual(
                    {t for n, t in types.items() if n in ("X", "Y", "dY", "dX")},
                    {dtype},
                )

    def test_mixed_kernel_names_never_collide(self):
        seen = {}
        for dtype in ("f16", "bf16"):
            for out in ("", "f32"):
                for kind, kernels, _ in self._kinds(dtype, out):
                    for k in kernels:
                        sig = tuple(self._ptr_dtypes(k).items())
                        prev = seen.setdefault(k.name, (sig, dtype, out))
                        # the same name may be reached only by an identical signature
                        self.assertEqual(prev[0], sig, k.name)

    def test_dispatch_candidate_sets_are_the_same_for_mixed_requests(self):
        n, c, h, w = self.SHAPE
        for dtype in ("fp16", "bf16"):
            for training in (True, False):
                a = dsp.dispatch_batchnorm_all(
                    _req(n, c, h, w, dtype=dtype, training=training)
                )
                b = dsp.dispatch_batchnorm_all(
                    _req(n, c, h, w, dtype=dtype, training=training, out_dtype="fp32")
                )
                self.assertTrue(a)
                self.assertEqual(
                    [r.candidate.name for r in a], [r.candidate.name for r in b]
                )
                self.assertTrue(all(r.spec.out_dtype == "f32" for r in b))
                self.assertTrue(all(r.spec.out_dtype == "" for r in a))
            for kw in ({"backward": True},):
                req = lambda **o: _req(n, c, h, w, dtype=dtype, **kw, **o)  # noqa: E731
                for group in (
                    dsp.dynamic_batchnorm_bwd_candidates(),
                    dsp.dynamic_batchnorm_bwd_split_candidates(),
                ):
                    for cand in group:
                        if isinstance(cand, dsp.BatchNormSplitCandidate):
                            self.assertEqual(
                                cand.plans(req()), cand.plans(req(out_dtype="fp32"))
                            )
                        else:
                            self.assertEqual(
                                cand.admits(req())[0],
                                cand.admits(req(out_dtype="fp32"))[0],
                                cand.name,
                            )
        # the narrow-x / wide-stream refusal reaches the candidates too
        bad = _req(n, c, h, w, dtype="fp32", out_dtype="fp16")
        self.assertEqual(dsp.dispatch_batchnorm_all(bad), ())

    def test_nhwc_mcw_ro_plans_follow_the_request(self):
        n, c, h, w = 32, 64, 16, 16
        for mode in ("infer", "train", "bwd"):
            for cand in dsp.dynamic_batchnorm_nhwc_candidates(mode):
                self.assertEqual(
                    cand.plans(n, c, h, w, "f16", ARCH),
                    cand.plans(n, c, h, w, "f16", ARCH, out_dtype="f32"),
                )
                self.assertEqual(
                    cand.plans(n, c, h, w, "f32", ARCH, out_dtype="f16"), ()
                )
        for mode in ("train", "bwd"):
            for cand in dsp.shipped_batchnorm_mcw_candidates(mode, "fp16"):
                self.assertEqual(
                    cand.admits(8, 8, 1, 64, "fp16", ARCH),
                    cand.admits(8, 8, 1, 64, "fp16", ARCH, "f32"),
                )
        for bwd in (False, True):
            for cand in dsp.dynamic_batchnorm_ro_candidates(bwd, "f16"):
                p = cand.plans("f16", 64, 128, 28, 28, 1024)
                q = cand.plans("f16", 64, 128, 28, 28, 1024, out_dtype="f32")
                self.assertEqual(p, q)
                self.assertEqual(
                    cand.plans("f32", 64, 128, 28, 28, 1024, out_dtype="f16"), []
                )

    def test_statistics_twin_is_the_same_dtype_kernel(self):
        cand = next(
            c
            for c in dsp.dynamic_batchnorm_bwd_candidates()
            if c.admits(
                _req(8, 8, 4, 4, dtype="fp16", backward=True, out_dtype="fp32")
            )[0]
        )
        plan = dsp.bwd_recompute_plan(cand, 8, dtype="fp16", out_dtype="fp32")
        self.assertIsNotNone(plan)
        twin_spec = plan.stats_candidate.select_spec(_req(8, 8, 4, 4, dtype="fp16"))
        self.assertEqual(twin_spec.out_dtype, "")
        self.assertIsNone(
            dsp.bwd_recompute_plan(cand, 8, dtype="fp32", out_dtype="fp16")
        )

    def test_numpy_reference_rounds_the_output_streams(self):
        import numpy as np

        from rocke.numeric.batchnorm_reference import (
            batchnorm_backward_reference,
            batchnorm_forward_reference,
            round_to_dtype,
        )

        rng = np.random.default_rng(3)
        x = round_to_dtype(rng.uniform(-1, 1, (4, 3, 5, 5)), "f16")
        g = round_to_dtype(rng.uniform(0.5, 1.5, 3), "f32")
        b = round_to_dtype(rng.uniform(-0.5, 0.5, 3), "f32")
        z = np.zeros(3)
        exact = batchnorm_forward_reference(x, g, b, z, z + 1, training=True)["y"]
        wide = batchnorm_forward_reference(
            x, g, b, z, z + 1, training=True, out_dtype="f32"
        )["y"]
        narrow = batchnorm_forward_reference(
            x, g, b, z, z + 1, training=True, out_dtype="f16"
        )["y"]
        np.testing.assert_array_equal(wide, exact.astype(np.float32).astype(np.float64))
        self.assertLessEqual(float(np.abs(wide - exact).max()), 1e-6)
        np.testing.assert_array_equal(
            narrow, exact.astype(np.float16).astype(np.float64)
        )
        self.assertGreater(float(np.abs(narrow - exact).max()), 1e-5)
        # backward: dy is stored as f32 (not rounded to f16), dx as the x dtype
        dy = rng.uniform(-1, 1, x.shape)
        ref = batchnorm_backward_reference(x, dy, g, dy_dtype="f32", dx_dtype="f16")
        ref32 = batchnorm_backward_reference(
            x, dy.astype(np.float32).astype(np.float64), g
        )
        self.assertLessEqual(float(np.abs(ref["dx"] - ref32["dx"]).max()), 1e-3)
        np.testing.assert_array_equal(
            ref["dx"], ref["dx"].astype(np.float16).astype(np.float64)
        )
