# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The shared RCR UniversalGemm family (``rcr_family``) of the fp16 and bf16
dispatchers: dtype spelling, per-context re-entry guards, and the K-proxy
pick's pin round trip."""

from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from rocke.dispatch import (
    GemmRequest,
    PinRefused,
    dispatch_gemm_bf16,
    dispatch_gemm_fp16,
)
from rocke.dispatch.core import pin_to_spec
from rocke.dispatch.gemm import GEMM_BF16_REGISTRY, GEMM_FP16_REGISTRY
from rocke.dispatch.gemm import common as C
from rocke.dispatch.gemm import g5_native as GN
from rocke.dispatch.gemm import selector as S
from rocke.dispatch.gemm.common import native_generic_spec, normalize_dtype
from rocke.dispatch.gemm.rcr_family import KPROXY_SPEC_ID

# the shipped selector default (root conftest): the review's K-proxy picks
# include the selector's
GEMM_SELECTOR_TESTS = True

_FAMILIES = (
    ("fp16", dispatch_gemm_fp16, GEMM_FP16_REGISTRY),
    ("bf16", dispatch_gemm_bf16, GEMM_BF16_REGISTRY),
)
# gfx950 K % 64 != 0 shapes: the K-proxy picks, among them the ones whose
# rounded-K pick is the selector's (cdna_selected), which the selected
# candidate refuses at the real K
_KTAIL = (
    (256, 768, 520),
    (512, 4096, 4104),
    (768, 4096, 520),
    (1024, 1024, 8200),
    (4096, 4096, 4104),
    (2048, 2048, 1000),
    (1000, 777, 520),
)


def _req(M, N, K, dtype="fp16", arch="gfx950", **kw):
    return GemmRequest(M=M, N=N, K=K, arch=arch, dtype=dtype, **kw)


def _key(r):
    return r.candidate.name, r.spec


def _clear():
    S.clear_cache()
    C._G5P_CACHE.clear()
    C._R2_PLAN_CACHE.clear()
    GN._RANK_CACHE.clear()


class TestDtypeSpelling(unittest.TestCase):
    def test_request_carries_the_canonical_dtype(self):
        for alias, canon in (
            ("half", "fp16"),
            ("F16", "fp16"),
            ("FP16", "fp16"),
            ("bfloat16", "bf16"),
            ("BFloat16", "bf16"),
            ("BF16", "bf16"),
        ):
            with self.subTest(alias=alias):
                self.assertEqual(normalize_dtype(alias), canon)
                self.assertEqual(_req(64, 64, 64, alias).dtype, canon)

    def test_bfloat16_dispatches_as_bf16(self):
        for M, N, K in ((4096, 4096, 4096), (2, 2560, 2048)):
            with self.subTest(shape=(M, N, K)):
                a = dispatch_gemm_bf16(_req(M, N, K, "bfloat16"))
                b = dispatch_gemm_bf16(_req(M, N, K, "bf16"))
                self.assertEqual(_key(a), _key(b))
                self.assertEqual(a.kernel_id, b.kernel_id)


class TestPerContextGuards(unittest.TestCase):
    """The K-proxy and native-pick re-entry guards hold only in the context
    (thread) that set them."""

    def test_kproxy_in_flight_elsewhere_keeps_this_threads_pick(self):
        req = _req(1024, 1024, 8200)
        serial = dispatch_gemm_fp16(req)
        self.assertEqual(serial.candidate.spec_id, KPROXY_SPEC_ID)
        entered, release = threading.Event(), threading.Event()

        def held(r):
            entered.set()
            release.wait(60)
            return dispatch_gemm_fp16(r)

        t = threading.Thread(target=C.r3_kproxy_dispatch, args=(req, held))
        t.start()
        try:
            self.assertTrue(entered.wait(60))
            other = dispatch_gemm_fp16(req)
        finally:
            release.set()
            t.join()
        self.assertEqual(_key(other), _key(serial))

    def test_g5n_bypass_is_per_context(self):
        req = _req(
            4096, 4096, 4096, arch="gfx942", layout="CRR", trans_a=True, trans_b=False
        )
        active = C._g5n_active(req)
        seen = []
        with C.g5n_bypass():
            self.assertFalse(C._g5n_active(req))
            t = threading.Thread(target=lambda: seen.append(C._g5n_active(req)))
            t.start()
            t.join()
        self.assertEqual(seen, [active])
        self.assertEqual(C._G5N_BYPASS.get(), 0)

    def test_threaded_ktail_dispatch_matches_serial(self):
        shapes = [
            (M, N, K)
            for M in (256, 1024, 4096)
            for N in (768, 2048)
            for K in (520, 1000, 2056, 4104, 8200)
        ]
        reqs = [_req(*s) for s in shapes]
        serial = [_key(dispatch_gemm_fp16(r)) for r in reqs]
        _clear()  # cold caches: the threads overlap in the rounded dispatches
        with ThreadPoolExecutor(8) as ex:
            threaded = list(ex.map(lambda r: _key(dispatch_gemm_fp16(r)), reqs))
        diff = [s for s, a, b in zip(shapes, serial, threaded) if a != b]
        self.assertEqual(diff, [])


class TestKProxyPin(unittest.TestCase):
    def test_kproxy_picks_report_the_kproxy_candidate(self):
        for dtype, dispatch, _reg in _FAMILIES:
            for M, N, K in _KTAIL:
                with self.subTest(dtype=dtype, shape=(M, N, K)):
                    r = dispatch(_req(M, N, K, dtype))
                    self.assertTrue(any("k-proxy" in e for e in r.explanation))
                    self.assertEqual(r.candidate.spec_id, KPROXY_SPEC_ID)
                    self.assertTrue(r.spec.trait.dtl_k_tail)

    def test_repin_of_each_pick_round_trips(self):
        # through the dispatcher and through the registry alone (what a sweep,
        # dispatch_*_all or a replay reaches)
        shapes = _KTAIL + ((4096, 4096, 4096), (2, 2560, 2048), (777, 333, 96))
        for dtype, dispatch, reg in _FAMILIES:
            for arch in ("gfx942", "gfx950"):
                for M, N, K in shapes:
                    with self.subTest(dtype=dtype, arch=arch, shape=(M, N, K)):
                        r = dispatch(_req(M, N, K, dtype, arch))
                        p = pin_to_spec(r.request, r.candidate, r.spec)
                        again = dispatch(p)
                        self.assertEqual(_key(again), _key(r))
                        if r.candidate.spec_id == KPROXY_SPEC_ID:
                            c = reg.select(p)
                            self.assertIs(c, r.candidate)
                            self.assertEqual(c.select_spec(p), r.spec)

    def test_kproxy_pin_refuses_where_the_kproxy_does_not_apply(self):
        for dtype, dispatch, reg in _FAMILIES:
            with self.subTest(dtype=dtype):
                c = reg.get(f"universal_gemm_{dtype}_cdna_kproxy")
                p = _req(
                    4096,
                    4096,
                    4096,
                    dtype,
                    algorithm=c.algorithm,
                    spec_id=KPROXY_SPEC_ID,
                )
                self.assertFalse(c.admits(p)[0])
                with self.assertRaises(PinRefused):
                    dispatch(p)

    def test_pinned_rounded_dispatch_still_takes_the_kproxy(self):
        # a request pinned to a registered candidate keeps that candidate
        # (the K-proxy runs the pin at the rounded K)
        r = dispatch_gemm_fp16(_req(4096, 4096, 4104))
        pin = replace(
            _req(4096, 4096, 4104),
            algorithm="universal_gemm",
            spec_id="cdna_dtl_pingpong_256x256",
        )
        p = dispatch_gemm_fp16(pin)
        self.assertEqual(p.candidate.spec_id, "cdna_dtl_pingpong_256x256")
        self.assertTrue(p.spec.trait.dtl_k_tail)
        self.assertEqual(r.candidate.spec_id, KPROXY_SPEC_ID)


class TestNativeGenericSpec(unittest.TestCase):
    def test_no_fallback_body_off_its_arches(self):
        base = dispatch_gemm_fp16(_req(4096, 4096, 4096)).spec
        self.assertIsNone(
            native_generic_spec(_req(256, 256, 256, arch="gfx1201"), base)
        )
        s = native_generic_spec(_req(250, 256, 256), base)
        self.assertIsNotNone(s)
        self.assertTrue(s.trait.kc_row_guard)
        self.assertTrue(s.trait.pad_m)


if __name__ == "__main__":
    unittest.main()
