# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dual-engine parity of the public ``lower_conv_direct_grouped`` entry point.

``kernels.conv.engine_bridge.lower_conv_direct_grouped`` flattens a
``DirectConv16cSpec`` / ``DirectConv4cSpec`` / ``DirectConvSpec`` into a dict
(``conv_direct_grouped_spec_to_dict``) for the C++ binding. Every spec field
that changes the emitted kernel must survive that flattening -- the problem
``dtype``, the 4c dgrad knobs (``dgrad_fused_weights``,
``dgrad_weights_lds``, ``stage_rows``, ``waves_q``) and the generic kernel's
fused-weight and row-stream knobs included -- or the C++ backend silently
returns a different kernel than the Python engine. The byte-identity gate covers the ``_emit.c`` parity
pair, not this binding path, so this test lowers those specs through both
backends and compares the ``.ll``.

The fp32 / tf32 problems (fp32 storage, and TF32 compute in the implicit
GEMM) are built by both engines too. ``TestF32BuilderParity`` compares the two
builders through every public conv entry point the backend has, with an
explicit ``backend`` on every call, and holds their refusals to the same text;
``TestCppLowererOnF32Ir`` holds the family-agnostic C++ *lowerer* to
byte-identity on the Python-built fp32 / tf32 kernels.

CPU only (no kernel launch). The binding and lowerer halves skip when the
``rocke_library_engine`` extension is not importable.

Run:
  PYTHONPATH=<engine build>/cpp/bindings:rocke/platform/python:rocke/library \\
      <python> -m pytest rocke/library/tests/test_conv_direct_grouped_backend_parity.py -v
"""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import unittest

from kernels.common import conv_direct_grouped as G
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_direct_grouped import (
    DirectConv4cSpec,
    DirectConv16cSpec,
    DirectConvProblem,
    DirectConvSpec,
    build_direct_conv,
    build_direct_conv_16c,
    is_valid_spec,
    is_valid_spec_4c,
    make_dgrad_4c_spec,
)
from kernels.common.conv_direct_grouped_wgrad_mfma import (
    GroupedWgradMfmaSpec,
    is_valid_grouped_wgrad_mfma_spec,
)
from kernels.common.conv_direct_grouped_wgrad_wmma import (
    GroupedWgradWmmaSpec,
    is_valid_grouped_wgrad_wmma_spec,
)
from kernels.common.conv_direct_nongrouped import (
    DirectNongroupedConvSpec,
    build_direct_conv_nongrouped,
)
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
)
from kernels.conv.engine_bridge import (
    conv_direct_grouped_spec_to_dict,
    lower_conv_direct_grouped,
    lower_conv_direct_nongrouped,
    lower_conv_implicit_gemm,
)
from rocke.core import backend as bk
from rocke.tests.lanes import BUILD_VARIANT, skip_until_reason

_HAS_ENGINE = importlib.util.find_spec("rocke_library_engine") is not None

#: The refusal of groups * cpg = groups * kpg = 2^31 (channel_totals_reason).
_TOTALS_2_31 = "groups * cpg = 2147483648 and groups * kpg = 2147483648 must fit in i32"
_SKIP = (
    ""
    if _HAS_ENGINE
    else skip_until_reason(
        BUILD_VARIANT, reason="rocke_library_engine extension not importable"
    )
)


def _p4(dtype, N=2, H=13, W=17, groups=32, K=3):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=groups,
        cpg=4,
        kpg=4,
        KH=K,
        KW=K,
        PAD=(K - 1) // 2,
        dtype=dtype,
    )


def _4c_cases():
    """(label, spec, arch) for the 4c forms this path must carry."""
    out = []
    for dtype in ("fp16", "bf16"):
        out.append(
            (f"4c_fprop_{dtype}", DirectConv4cSpec(problem=_p4(dtype)), "gfx950")
        )
        out.append(
            (
                f"4c_fprop_{dtype}_1x1",
                DirectConv4cSpec(problem=_p4(dtype, H=7, W=15, K=1), block_q=8),
                "gfx942",
            )
        )
        for fused, lds in ((False, False), (True, False), (True, True)):
            spec = make_dgrad_4c_spec(
                _p4(dtype), dgrad_fused_weights=fused, dgrad_weights_lds=lds
            )
            out.append(
                (f"4c_dgrad_{dtype}_fw{int(fused)}_lds{int(lds)}", spec, "gfx950")
            )
        # Fused without LDS staging is also legal on gfx942.
        spec = make_dgrad_4c_spec(_p4(dtype, N=1, H=7, W=13), dgrad_fused_weights=True)
        out.append((f"4c_dgrad_{dtype}_fw1_gfx942", spec, "gfx942"))
        # Row-staged form (stage_rows, waves_q = block_q / 4), 3x3 and 1x1.
        for bq, bg, K in ((4, 16, 3), (8, 32, 3), (4, 32, 1)):
            spec = make_dgrad_4c_spec(
                _p4(dtype, K=K),
                block_q=bq,
                block_groups=bg,
                dgrad_fused_weights=True,
                dgrad_weights_lds=True,
                stage_rows=True,
            )
            out.append((f"4c_dgrad_{dtype}_sr_bq{bq}_bg{bg}_k{K}", spec, "gfx950"))
    return out


def _pg(dtype, N=2, H=9, W=17, groups=8, cpg=16, kpg=16, K=3):
    return DirectConvProblem(
        N=N, H=H, W=W, groups=groups, cpg=cpg, kpg=kpg, KH=K, KW=K,
        PAD=(K - 1) // 2, dtype=dtype,
    )  # fmt: skip


#: Row-stream knob stack of the generic kernel (the dispatch's picks).
_STREAM = {"prefetch_rows": 2, "lds_only_sync": True, "xcd_tiles": True}


def _generic_cases():
    """(label, spec, arch) over the generic kernel's paths and knobs."""
    S = DirectConvSpec
    out = []
    for dt in ("fp16", "bf16"):
        out += [
            (f"fw_{dt}", S(problem=_pg(dt), block_groups=2, dgrad_fused_weights=True, row_guard=True), "gfx950"),
            (f"prepass_5x5_{dt}", S(problem=_pg(dt, groups=4, cpg=24, kpg=12, K=5), block_groups=1, block_h=4), "gfx950"),
            (f"rk_persistent_{dt}", S(problem=_pg(dt, groups=4), block_groups=1, block_h=4, persistent_grid=True, runtime_k_loop=True, persistent_rounds=16), "gfx950"),
            (f"wq2_wk2_{dt}", S(problem=_pg(dt, groups=4, cpg=32), block_q=32, block_groups=1, waves_q=2, waves_k=2), "gfx950"),
            (f"rtc_{dt}", S(problem=_pg(dt, groups=4, cpg=24, kpg=24), block_groups=1, runtime_channels=True, k_atoms=2, m_tiles=2), "gfx950"),
            (f"preload_sb_{dt}", S(problem=_pg(dt, groups=4), block_groups=2, preload_weights=True, double_buffer=False), "gfx950"),
            (
                f"stream_fwl_c16_{dt}",
                S(problem=_pg(dt, N=9, H=10, W=13, groups=32), block_groups=2,
                  dgrad_fused_weights=True, dgrad_weights_lds=True, waves_per_eu=4,
                  lds_pad=8, stage_out=True, row_guard=True, **_STREAM),
                "gfx950",
            ),
            (
                f"stream_bh_{dt}",
                S(problem=_pg(dt, N=8, H=11, W=19, groups=32), block_q=32,
                  block_groups=2, block_h=8, dgrad_fused_weights=True,
                  dgrad_weights_lds=True, lds_pad=8, stage_out=True, row_guard=True,
                  row_exit=True, **_STREAM),
                "gfx950",
            ),
            (
                f"stream_wm2_k32_{dt}",
                S(problem=_pg(dt, N=8, H=7, W=14, groups=16, cpg=32, kpg=32),
                  block_groups=1, fold_k32=True, dgrad_fused_weights=True,
                  dgrad_weights_lds=True, waves_m=2, lds_pad=8, stage_out=True,
                  **_STREAM),
                "gfx950",
            ),
            (
                f"stream_fw_wm2_5x5_{dt}",
                S(problem=_pg(dt, N=2, H=9, W=14, groups=8, cpg=8, kpg=32, K=5),
                  block_groups=1, block_h=4, dgrad_fused_weights=True,
                  prefetch_rows=3, lds_only_sync=True, waves_m=2, stage_out=True),
                "gfx950",
            ),
        ]  # fmt: skip
    out.append(
        (
            "stream_gfx942_fp16",
            S(
                problem=_pg("fp16"),
                block_groups=2,
                block_h=4,
                dgrad_fused_weights=True,
                prefetch_rows=2,
                lds_only_sync=True,
                lds_pad=8,
            ),
            "gfx942",
        )
    )
    return out


class TestChannelTotals(unittest.TestCase):
    """Every validator whose C++ builder keeps a channel total in an ``int``
    refuses ``groups * cpg`` or ``groups * kpg`` past i32 first, with
    ``channel_totals_reason``'s text; the host ctest
    ``conv_direct_dw_dgrad_host`` pins the C++ validators to the same
    literal, and ``TestBackendBoth`` compares the bound engines."""

    def test_validators_refuse_2_31_channels(self):
        def p(groups, ch):
            return _pg("fp16", N=1, H=8, W=8, groups=groups, cpg=ch, kpg=ch)

        cases = [
            (G.DirectConv16cSpec, G.is_valid_spec_16c, 1 << 27, 16),
            (G.DirectConv4cSpec, G.is_valid_spec_4c, 1 << 29, 4),
            (G.DirectConv8cSpec, G.is_valid_spec_8c, 1 << 28, 8),
            (G.DirectConv32cSpec, G.is_valid_spec_32c, 1 << 26, 32),
            (G.DirectConvSpec, G.is_valid_spec, 1 << 27, 16),
            (G.DirectConvWgradSpec, G.is_valid_wgrad_spec, 1 << 27, 16),
            (G.DirectConvDgradSpec, G.is_valid_dgrad_spec, 1 << 27, 16),
            (G.DirectDepthwiseSpec, G.is_valid_depthwise_spec, 1 << 30, 2),
            (G.DirectDepthwiseColSpec, G.is_valid_depthwise_col_spec, 1 << 30, 2),
            (
                G.DirectDepthwiseSpatialSpec,
                G.is_valid_depthwise_spatial_spec,
                1 << 30,
                2,
            ),
            (GroupedWgradMfmaSpec, is_valid_grouped_wgrad_mfma_spec, 1 << 28, 8),
            (GroupedWgradWmmaSpec, is_valid_grouped_wgrad_wmma_spec, 1 << 28, 8),
        ]
        for cls, valid, groups, ch in cases:
            with self.subTest(spec=cls.__name__):
                spec = cls(problem=p(groups, ch))
                self.assertEqual(valid(spec, "gfx950"), (False, _TOTALS_2_31))
                # One channel fewer per group fits.
                ok, why = valid(cls(problem=p(groups, ch - 1)), "gfx950")
                self.assertNotEqual(why, _TOTALS_2_31)


class TestDepthwiseSpatialRowTile(unittest.TestCase):
    """The spatial depthwise validator refuses a negative block_h and a row
    tile whose launch grid, ``N * ceil(Ho / block_h)`` along z, passes the
    65535 cap; the host ctest ``conv_direct_dw_dgrad_host`` pins the C++
    validator to the same reasons."""

    def _spec(self, N, block_h):
        p = _pg("fp16", N=N, H=64, W=64, groups=8, cpg=1, kpg=1)
        return G.DirectDepthwiseSpatialSpec(problem=p, block_h=block_h)

    def test_negative_block_h_refused(self):
        spec = self._spec(2, -1)
        self.assertEqual(
            G.is_valid_depthwise_spatial_spec(spec, "gfx950"),
            (False, "block_h must be >= 0 (got -1)"),
        )
        with self.assertRaisesRegex(ValueError, "block_h must be >= 0"):
            spec.validate()

    def test_grid_z_cap(self):
        # Ho = 64: N=4096 with block_h 4 gives 65536 z blocks, block_h 8 32768.
        for N, block_h, reason in (
            (4096, 1, "grid Z 262144 exceeds the hardware cap of 65535"),
            (4096, 4, "grid Z 65536 exceeds the hardware cap of 65535"),
            (65536, 0, "grid Z 65536 exceeds the hardware cap of 65535"),
        ):
            with self.subTest(N=N, block_h=block_h):
                self.assertEqual(
                    G.is_valid_depthwise_spatial_spec(self._spec(N, block_h), "gfx950"),
                    (False, reason),
                )
        for N, block_h in ((4096, 8), (65535, 0), (1023, 64)):
            with self.subTest(N=N, block_h=block_h):
                spec = self._spec(N, block_h)
                self.assertEqual(
                    G.is_valid_depthwise_spatial_spec(spec, "gfx950"), (True, "ok")
                )
                self.assertLessEqual(
                    G.direct_launch_geometry(spec)[0][2], G.DIRECT_MAX_GRID_DIM
                )


class TestDepthwiseSpatialBlockH(unittest.TestCase):
    """``DirectDepthwiseSpatialSpec.block_h`` is bounded to
    ``0..DW_SPATIAL_MAX_BLOCK_H`` and the launch's grid z,
    ``N * ceil(Ho / block_h)``, to 65535, in the validator and ``validate()``
    alike; the host ctest ``conv_direct_dw_dgrad_host``
    (``test_depthwise_spatial_block_h_bounds``) pins the C++ validators to
    the same literals."""

    def test_bounds(self):
        cases = [
            (2, 16, None),
            (2, 1024, None),
            (2, -1, "block_h must be >= 0 (got -1)"),
            (2, 1025, "block_h must be <= 1024 (got 1025)"),
            (4096, 2, "grid Z 77824 exceeds the hardware cap of 65535"),
            (65536, 0, "grid Z 65536 exceeds the hardware cap of 65535"),
        ]
        for n, block_h, want in cases:
            with self.subTest(N=n, block_h=block_h):
                # Ho = 37: block_h 16 leaves a partial last row tile.
                prob = _pg("fp16", N=n, H=37, W=16, groups=8, cpg=1, kpg=1)
                spec = G.DirectDepthwiseSpatialSpec(problem=prob, block_h=block_h)
                ok, why = G.is_valid_depthwise_spatial_spec(spec, "gfx942")
                if want is None:
                    self.assertTrue(ok, why)
                    continue
                self.assertEqual((ok, why), (False, want))
                if not 0 <= block_h <= G.DW_SPATIAL_MAX_BLOCK_H:
                    with self.assertRaisesRegex(ValueError, f"^{re.escape(want)}$"):
                        spec.validate()


class TestSpecToDict(unittest.TestCase):
    """CPU-only: the flattened dict carries every kernel-shaping field."""

    def test_4c_dgrad_fields_forwarded(self):
        spec = make_dgrad_4c_spec(
            _p4("bf16"),
            block_q=8,
            dgrad_fused_weights=True,
            dgrad_weights_lds=True,
            stage_rows=True,
        )
        d = conv_direct_grouped_spec_to_dict(spec, "4c")
        self.assertEqual(d["problem"]["dtype"], "bf16")
        self.assertIs(d["dgrad_fused_weights"], True)
        self.assertIs(d["dgrad_weights_lds"], True)
        self.assertIs(d["stage_rows"], True)
        self.assertEqual(d["waves_q"], 2)
        self.assertNotIn("fold_k32", d)

    def test_4c_every_kernel_field_forwarded(self):
        # Every DirectConv4cSpec field except the problem (nested) reaches the
        # binding, and the problem carries its dtype: a field that is not
        # forwarded would silently build the old kernel on the cpp path.
        for _label, spec, _arch in _4c_cases():
            d = conv_direct_grouped_spec_to_dict(spec, "4c")
            self.assertEqual(d["problem"]["dtype"], spec.problem.dtype)
            for f in dataclasses.fields(spec):
                if f.name == "problem":
                    continue
                with self.subTest(field=f.name):
                    self.assertIn(f.name, d)
                    self.assertEqual(d[f.name], getattr(spec, f.name))

    def test_generic_every_kernel_field_forwarded(self):
        # Every DirectConvSpec field except the problem (nested) reaches the
        # binding, with non-default values for the fused-weight and
        # row-stream knobs.
        for label, spec, _arch in _generic_cases():
            d = conv_direct_grouped_spec_to_dict(spec, "generic")
            self.assertEqual(d["problem"]["dtype"], spec.problem.dtype)
            for f in dataclasses.fields(spec):
                if f.name == "problem":
                    continue
                with self.subTest(case=label, field=f.name):
                    self.assertIn(f.name, d)
                    self.assertEqual(d[f.name], getattr(spec, f.name))


@unittest.skipIf(bool(_SKIP), _SKIP)
class TestBackendBoth(unittest.TestCase):
    """python vs cpp through the public backend entry (``.ll`` equality).

    The two engines' serialized IR is not compared: the 4c and 16c loops
    disagree on a ``scf.for`` attribute (``elide_trailing_barrier``) that has
    no effect on a loop without a barrier, and the byte-identity gate is on
    the lowered ``.ll``."""

    def _check(self, cases, kind):
        for label, spec, arch in cases:
            with self.subTest(case=label, arch=arch):
                if kind == "4c":
                    ok, why = is_valid_spec_4c(spec, arch=arch)
                    self.assertTrue(ok, why)
                py = lower_conv_direct_grouped(
                    spec, kind=kind, arch=arch, backend="python"
                )
                self.assertIn(spec.kernel_name(), py.llvm_text)
                cpp = lower_conv_direct_grouped(
                    spec, kind=kind, arch=arch, backend="cpp"
                )
                self.assertEqual(cpp.llvm_text, py.llvm_text)

    def test_4c(self):
        self._check(_4c_cases(), "4c")

    def test_generic(self):
        for label, spec, arch in _generic_cases():
            with self.subTest(case=label):
                ok, why = is_valid_spec(spec, arch=arch)
                self.assertTrue(ok, why)
        self._check(_generic_cases(), "generic")

    def test_generic_rejects_match(self):
        # Every validate() / is_valid_spec reject reason, ZeroDivisionError
        # text included, is identical in both engines (the C++ engine
        # prefixes its lowering context).
        R = dataclasses.replace
        base = DirectConvSpec(
            problem=_pg("bf16", N=9, H=14, W=13, groups=32),
            block_groups=2,
            dgrad_fused_weights=True,
            dgrad_weights_lds=True,
        )
        plain = R(base, dgrad_fused_weights=False, dgrad_weights_lds=False)
        bad = [
            R(base, problem=R(base.problem, dtype="fp64")),
            R(base, problem=R(base.problem, PAD=0)),
            R(base, problem=R(base.problem, kpg=6)),
            R(base, problem=R(base.problem, stride=2)),
            R(base, block_groups=0),
            R(base, block_groups=3),
            R(base, waves_m=0),
            R(base, waves_q=0),
            R(base, waves_k=0),
            R(base, block_q=24),
            R(base, block_h=-4),
            R(base, fold_k32=True),
            R(base, block_q=16, waves_q=2),
            R(base, runtime_k_loop=True),
            R(base, dgrad_fused_weights=False),
            R(base, problem=R(base.problem, cpg=64, kpg=64), block_groups=1),
            R(base, waves_per_eu=-1),
            R(base, prefetch_rows=4),
            R(base, stage_out=True, problem=R(base.problem, kpg=8)),
            R(base, lds_pad=4),
            R(base, waves_m=2),
            R(base, lds_only_sync=True, double_buffer=False),
            R(base, xcd_tiles=True, problem=R(base.problem, N=4)),
            R(plain, row_guard=True),
            R(plain, persistent_grid=True, row_exit=True),
            R(plain, persistent_grid=True, xcd_tiles=True),
            R(plain, runtime_channels=True, k_atoms=1, m_tiles=1, lds_pad=8),
            R(
                plain,
                problem=R(base.problem, groups=64, cpg=32, kpg=32),
                block_q=96,
                block_groups=8,
                lds_pad=8,
                stage_out=True,
            ),
        ]
        for spec in bad:
            msgs = []
            for backend in ("python", "cpp"):
                with self.assertRaises(Exception) as cm:
                    lower_conv_direct_grouped(
                        spec, kind="generic", arch="gfx950", backend=backend
                    )
                msgs.append(str(cm.exception))
            with self.subTest(reason=msgs[0]):
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)
        # Target-dependent rejects: no transpose LDS reads, no XCD count.
        for spec, needle in (
            (base, "ds_read_b64_tr_b16"),
            (R(base, dgrad_weights_lds=False, xcd_tiles=True), "xcd_tiles"),
        ):
            msgs = []
            for backend in ("python", "cpp"):
                with self.assertRaises(Exception) as cm:
                    lower_conv_direct_grouped(
                        spec, kind="generic", arch="gfx942", backend=backend
                    )
                msgs.append(str(cm.exception))
            with self.subTest(needle=needle):
                self.assertIn(needle, msgs[0])
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)

    def test_channel_totals_rejects_match(self):
        # groups * cpg past i32: both engines refuse with the same reason
        # (the C++ engine prefixes its lowering context).
        for spec, kind in (
            (DirectConvSpec(problem=_pg("bf16", groups=1 << 27)), "generic"),
            (DirectConv4cSpec(problem=_p4("fp16", groups=1 << 29)), "4c"),
        ):
            msgs = []
            for backend in ("python", "cpp"):
                with self.assertRaises(Exception) as cm:
                    lower_conv_direct_grouped(
                        spec, kind=kind, arch="gfx950", backend=backend
                    )
                msgs.append(str(cm.exception))
            with self.subTest(kind=kind):
                self.assertTrue(msgs[0].endswith(_TOTALS_2_31), msgs)
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)

    def test_4c_rejects_match(self):
        # The dtype reject reason is identical in both engines (the C++ engine
        # prefixes its lowering context). fp64 is unsupported in both; the
        # fp32 / tf32 refusal is TestF32BuilderParity.test_4c_refusals_match.
        spec = DirectConv4cSpec(problem=_p4("fp64"))
        msgs = []
        for backend in ("python", "cpp"):
            with self.assertRaises(Exception) as cm:
                lower_conv_direct_grouped(
                    spec, kind="4c", arch="gfx950", backend=backend
                )
            msgs.append(str(cm.exception))
        self.assertIn("unsupported dtype", msgs[0])
        self.assertTrue(msgs[1].endswith(msgs[0]), msgs)

    def test_stage_rows_rejects_match(self):
        # The stage_rows validator reasons are identical in both engines.
        p = _p4("bf16")
        base = make_dgrad_4c_spec(
            p, dgrad_fused_weights=True, dgrad_weights_lds=True, stage_rows=True
        )
        R = dataclasses.replace
        bad = [
            R(base, block_q=8),
            R(base, waves_q=0),
            R(base, dgrad_weights_lds=False),
            R(base, stage_rows=False, block_q=8, waves_q=2),
            R(base, problem=R(base.problem, PAD=0)),
            R(base, block_q=68, waves_q=17),
        ]
        for spec in bad:
            msgs = []
            for backend in ("python", "cpp"):
                with self.assertRaises(Exception) as cm:
                    lower_conv_direct_grouped(
                        spec, kind="4c", arch="gfx950", backend=backend
                    )
                msgs.append(str(cm.exception))
            with self.subTest(reason=msgs[0]):
                self.assertTrue(msgs[0].startswith("DirectConv4cSpec "))
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)

    def test_target_and_tap_rejects_match(self):
        # Target-dependent (no transpose LDS reads on gfx942) and the tap bound
        # (the C++ builder's per-tap arrays): the same reason in both engines.
        cases = [
            (
                make_dgrad_4c_spec(
                    _p4("bf16"), dgrad_fused_weights=True, dgrad_weights_lds=True
                ),
                "gfx942",
                "ds_read_b64_tr_b16",
            ),
            (DirectConv4cSpec(problem=_p4("fp16", K=5)), "gfx950", "KH*KW <= 16"),
        ]
        for spec, arch, needle in cases:
            msgs = []
            for backend in ("python", "cpp"):
                with self.assertRaises(Exception) as cm:
                    lower_conv_direct_grouped(
                        spec, kind="4c", arch=arch, backend=backend
                    )
                msgs.append(str(cm.exception))
            with self.subTest(arch=arch, needle=needle):
                self.assertIn(needle, msgs[0])
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)


# ---------------------------------------------------------------------------
# fp32 storage / TF32 compute: both engines build them
# ---------------------------------------------------------------------------

#: (arch, TF32 warp tile m=n, k) of the implicit-GEMM TF32 atoms.
_TF32_ATOMS = (("gfx950", 16, 32), ("gfx942", 16, 8))
_F32_DTYPES = ("fp32", "tf32")


def _igemm_tf32(m, k, mma_dtype="tf32"):
    dtype = "fp32" if mma_dtype else "fp16"
    return ImplicitGemmConvSpec(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=32, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype, dtype, dtype, mma_dtype=mma_dtype),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=m,
        warp_tile_n=m,
        warp_tile_k=k,
        epilogue="cshuffle",
    )


def _nongrouped(dtype):
    return DirectNongroupedConvSpec(
        problem=DirectConvProblem(
            N=1, H=8, W=32, groups=1, cpg=32, kpg=64, dtype=dtype
        ),
        tile_h=4,
        tile_w=32,
        tile_k=64,
        ck=16,
        waves_m=2,
        waves_n=2,
        lds_pad=4 if dtype in _F32_DTYPES else 8,
    )


def _lower(family, spec, arch, backend):
    """Lower ``spec`` through the public backend entry point of ``family``
    (``conv_implicit_gemm``, ``conv_direct_nongrouped`` or a
    ``conv_direct_grouped`` kind), with an explicit ``backend``."""
    if family == "conv_implicit_gemm":
        return lower_conv_implicit_gemm(spec, arch=arch, backend=backend)
    if family == "conv_direct_nongrouped":
        return lower_conv_direct_nongrouped(spec, arch=arch, backend=backend)
    return lower_conv_direct_grouped(spec, kind=family, arch=arch, backend=backend)


def _f32_cases():
    """(label, family, spec, arch) of every spec kind the backend lowers, in
    fp32 storage and with TF32 compute, on both TF32 arches."""
    S = DirectConvSpec
    out = []
    for arch, m, k in _TF32_ATOMS:
        out.append(
            (f"igemm_tf32_{arch}", "conv_implicit_gemm", _igemm_tf32(m, k), arch)
        )
        for dt in _F32_DTYPES:
            out += [
                (f"16c_{dt}_{arch}", "16c", DirectConv16cSpec(problem=_pg(dt)), arch),
                (f"16c_nofold_{dt}_{arch}", "16c", DirectConv16cSpec(problem=_pg(dt), fold_k32=False), arch),
                (f"generic_{dt}_{arch}", "generic", S(problem=_pg(dt), block_groups=2), arch),
                (f"generic_k32_{dt}_{arch}", "generic", S(problem=_pg(dt, groups=4, cpg=32, kpg=32), block_groups=2, fold_k32=True), arch),
                (f"generic_rtc_{dt}_{arch}", "generic", S(problem=_pg(dt, groups=4, cpg=24, kpg=24), block_groups=1, runtime_channels=True, k_atoms=2, m_tiles=2), arch),
                # The waves_k == 1 preload, waves_m and stage_out at fp32
                # storage width.
                (f"generic_pw_wm2_so_{dt}_{arch}", "generic",
                 S(problem=_pg(dt, groups=4, kpg=32), block_groups=1, block_h=4,
                   preload_weights=True, waves_m=2, stage_out=True, lds_pad=8,
                   prefetch_rows=2, lds_only_sync=True), arch),
                (f"nongrouped_{dt}_{arch}", "conv_direct_nongrouped", _nongrouped(dt), arch),
            ]  # fmt: skip
    return out


def _refusals(family, spec, arch):
    """The python and cpp refusals of ``spec`` (each must refuse)."""
    msgs = []
    for backend in ("python", "cpp"):
        try:
            _lower(family, spec, arch, backend)
        except Exception as e:  # noqa: BLE001 -- the reason is what is compared
            msgs.append(str(e))
        else:
            raise AssertionError(f"the {backend} backend built {spec.kernel_name()}")
    return msgs


@unittest.skipIf(bool(_SKIP), _SKIP)
class TestF32BuilderParity(unittest.TestCase):
    """The C++ conv builders build every fp32 / tf32 spec their Python twins
    do: the same ``.ll`` through the public entry points, and the same
    refusals. Each call names its backend, so the result does not depend on
    the lane (``ROCKE_BACKEND``) the suite runs in."""

    def test_python_and_cpp_builders_agree(self):
        for label, family, spec, arch in _f32_cases():
            with self.subTest(case=label):
                py = _lower(family, spec, arch, "python")
                self.assertEqual(py.backend, bk.BACKEND_PYTHON)
                self.assertIn(spec.kernel_name(), py.llvm_text)
                self.assertNotIn("half", py.llvm_text)
                cpp = _lower(family, spec, arch, "cpp")
                self.assertEqual(cpp.backend, bk.BACKEND_CPP)
                self.assertEqual(cpp.llvm_text, py.llvm_text)

    def test_both_compares_them(self):
        # ``both`` compares the two builders' serialized IR and .ll and never
        # substitutes the Python result. Two families are left to the .ll
        # comparison above, for every dtype: the 16c loops differ in a no-op
        # scf.for attribute (see TestBackendBoth), and the implicit-GEMM
        # builders spell some loads and stores with different op aliases
        # (buffer_load_vN / buffer_load_vN_f16, smem_store / smem_store_vN_f32)
        # that lower to the same .ll.
        for label, family, spec, arch in _f32_cases():
            if family in ("16c", "conv_implicit_gemm"):
                continue
            with self.subTest(case=label):
                res = _lower(family, spec, arch, "both")
                self.assertEqual(res.backend, bk.BACKEND_BOTH)
                self.assertIn(spec.kernel_name(), res.llvm_text)

    def test_4c_refusals_match(self):
        # No 4x4 TF32 or fp32 atom: both engines refuse fp32 / tf32 4c with
        # the same reason (the C++ engine prefixes its lowering context), and
        # ``both`` reports the refusal rather than a mismatch.
        for arch, _m, _k in _TF32_ATOMS:
            for dt in _F32_DTYPES:
                for spec in (
                    DirectConv4cSpec(problem=_p4(dt)),
                    DirectConv4cSpec(problem=_p4(dt), dgrad_fused_weights=True),
                ):
                    with self.subTest(arch=arch, dtype=dt, name=spec.kernel_name()):
                        msgs = _refusals("4c", spec, arch)
                        self.assertIn("no 4x4 TF32/fp32", msgs[0])
                        self.assertTrue(msgs[1].endswith(msgs[0]), msgs)
                        with self.assertRaisesRegex(ValueError, "no 4x4 TF32/fp32"):
                            _lower("4c", spec, arch, "both")

    def test_storage_width_refusals_match(self):
        # Refused only at fp32 storage width, by both engines alike: the
        # preloaded weights' VGPRs and the stage_out LDS footprint.
        cases = []
        for dt in _F32_DTYPES:
            preload = DirectConvSpec(
                problem=_pg(dt, groups=4, cpg=32, kpg=32),
                block_groups=1,
                preload_weights=True,
            )
            staged = DirectConvSpec(
                problem=_pg(dt, groups=8, cpg=64, kpg=64),
                block_q=64,
                block_groups=2,
                double_buffer=False,
                stage_out=True,
            )
            cases += [
                (preload, "gfx950", "weight preload needs 144 VGPRs"),
                (staged, "gfx942", "LDS footprint 104448 B"),
            ]
        for spec, arch, needle in cases:
            with self.subTest(dtype=spec.problem.dtype, needle=needle):
                fp16 = dataclasses.replace(
                    spec, problem=dataclasses.replace(spec.problem, dtype="fp16")
                )
                self.assertTrue(is_valid_spec(fp16, arch=arch)[0])
                msgs = _refusals("generic", spec, arch)
                self.assertIn(needle, msgs[0])
                self.assertTrue(msgs[1].endswith(msgs[0]), msgs)


class TestCppLowererOnF32Ir(unittest.TestCase):
    """The C++ lowerer is family-agnostic, so it must lower the Python-built
    fp32 / tf32 kernels to the same ``.ll`` as the Python lowerer -- the XF32
    MFMAs on gfx942, the BF16x3 split on gfx950 and the exact fp32 atoms.
    Each lowerer is called directly, so a C++ refusal fails here instead of
    passing as a Python fallback. It needs the shared engine, not the library
    module."""

    def test_lowerers_agree(self):
        from rocke.core.ir_serialize import serialize
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from rocke.tests.engines import native_engine_or_skip

        native_engine_or_skip()  # before the sweep: no case runs without it

        cases = []
        for arch, m, k in _TF32_ATOMS:
            cases.append(
                (f"igemm_tf32_{arch}", arch,
                 lambda a=arch, m=m, k=k: build_implicit_gemm_conv(_igemm_tf32(m, k), arch=a))
            )  # fmt: skip
            for dt in _F32_DTYPES:
                cases += [
                    (f"16c_{dt}_{arch}", arch,
                     lambda a=arch, d=dt: build_direct_conv_16c(DirectConv16cSpec(problem=_pg(d)), arch=a)),
                    (f"generic_{dt}_{arch}", arch,
                     lambda a=arch, d=dt: build_direct_conv(DirectConvSpec(problem=_pg(d), block_groups=2), arch=a)),
                    (f"nongrouped_{dt}_{arch}", arch,
                     lambda a=arch, d=dt: build_direct_conv_nongrouped(_nongrouped(d), arch=a)),
                ]  # fmt: skip
        for label, arch, build in cases:
            with self.subTest(case=label):
                kernel = build()
                py = _lower_kernel_to_llvm_python(kernel, arch=arch)
                cpp = bk._lower_via_cpp_engine(serialize(kernel), arch)
                self.assertEqual(cpp, py)


if __name__ == "__main__":
    unittest.main()
