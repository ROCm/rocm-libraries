# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only guards of the universal GEMM spec and its C++ staged builder.

* ``ab_double_buffer`` is ``Optional[bool]``: the kernel name keys on
  ``is True`` / ``is False`` and the body on ``bool()``, so a non-bool such as
  ``1`` would build the double-buffered body under the automatic name.
  ``is_valid_spec`` refuses it. (The C++ spec carries a C ``bool``, so it
  cannot hold a non-bool value.)
* ``dtl_issue_spread`` spreads a tile's DTL issues over every MFMA of the
  spread window. The C++ staged builder kept them in a table of 256 MFMA rows,
  and a valid spec with more MFMAs per K tile (one wave of 16x16x16 atoms over
  a 128x128x128 tile: 512) wrote past it. With the binding built, both engines
  must build these specs to the same IR.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from rocke.core import backend
from rocke.instances.common.gemm_universal import (
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    is_valid_spec,
    mono_data_spec,
)


def _engine():
    try:
        import rocke_engine  # type: ignore
    except ImportError:
        return None
    return rocke_engine


_VP_TILE = TileSpec(128, 128, 64, 2, 2, 1, 16, 16, 32)


def _vp_spec(**trait):
    tr = TraitSpec(pipeline="compv4", epilogue="default", **trait)
    return UniversalGemmSpec(
        name="g", tile=_VP_TILE, trait=tr, data=mono_data_spec("fp16")
    )


class AbDoubleBufferTypeTest(unittest.TestCase):
    def test_non_bool_refused(self):
        for v in (1, 0, "True"):
            with self.subTest(value=v):
                ok, why = is_valid_spec(_vp_spec(ab_double_buffer=v), "gfx950")
                self.assertFalse(ok)
                self.assertEqual(
                    why, f"ab_double_buffer must be None, True or False (got {v!r})"
                )

    def test_bool_and_none_keep_their_verdict(self):
        for v in (None, True, False):
            with self.subTest(value=v):
                ok, why = is_valid_spec(_vp_spec(ab_double_buffer=v), "gfx950")
                self.assertNotIn("must be None, True or False", why)

    def test_names_differ_by_value(self):
        names = {
            v: _vp_spec(ab_double_buffer=v).kernel_name() for v in (None, True, False)
        }
        self.assertEqual(len(set(names.values())), 3)


# One wave of 16x16x16 atoms over a 128x128x128 tile: 8 x 8 MFMAs per K atom
# and 8 K atoms, 512 MFMAs per K tile.
_SPREAD = UniversalGemmSpec(
    name="spread",
    tile=TileSpec(128, 128, 128, 1, 1, 1, 16, 16, 16),
    trait=TraitSpec(
        pipeline="compv4",
        epilogue="default",
        direct_to_lds=True,
        dtl_prefetch=True,
        dtl_stages=2,
        dtl_issue_spread=True,
    ),
    data=mono_data_spec("fp16"),
)


class IssueSpreadSpanTest(unittest.TestCase):
    """The spread windows: the whole K tile (plain staged order) and one K
    atom (in-stream barrier, fragment prefetch)."""

    _FORMS = (
        {},
        {"dtl_stream_barrier": True},
        {"dtl_frag_prefetch": True},
    )

    def _specs(self):
        for kw in self._FORMS:
            yield kw, replace(_SPREAD, trait=replace(_SPREAD.trait, **kw))

    def test_specs_are_valid(self):
        for kw, s in self._specs():
            with self.subTest(**kw):
                ok, why = is_valid_spec(s, "gfx950")
                self.assertTrue(ok, why)

    def test_both_engines_build_the_same_ir(self):
        if _engine() is None:
            self.skipTest("rocke_engine binding not built")
        for kw, s in self._specs():
            with self.subTest(**kw):
                r = backend.lower_universal_gemm(s, arch="gfx950", backend="both")
                self.assertIn("llvm.amdgcn.mfma", r.llvm_text)


if __name__ == "__main__":
    unittest.main()
