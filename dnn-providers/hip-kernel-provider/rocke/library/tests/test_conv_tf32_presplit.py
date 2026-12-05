# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TF32 global pre-split pre-pass (``conv_tf32_presplit``).

CPU: spec validation, the per-thread width chooser, the image size, the chunk
interleave and the kernel ABI. GPU (gfx950): the pre-split image of a tensor
equals, bit for bit, the BF16x3 split of a host reference, in the chunk layout
a conv loader of each width reads.
"""

from __future__ import annotations

import ctypes
import importlib.util
import unittest

import numpy as np

from kernels.common.conv_tf32_presplit import (
    TF32_PRESPLIT_ALIGN,
    Tf32PresplitSpec,
    build_conv_tf32_presplit,
    tf32_presplit_grid,
    tf32_presplit_image_nbytes,
    tf32_presplit_interleave,
    tf32_presplit_signature,
    tf32_presplit_spec_for,
    tf32_presplit_vec,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def split_reference(x: np.ndarray) -> tuple:
    """``(big, small)`` uint16 bit patterns of the BF16x3 split of the fp32
    array ``x`` (no NaN inputs): ``big`` is ``x`` rounded to bf16 (nearest
    even) and capped at the largest finite bf16 of its sign, ``small`` is
    ``x - big`` rounded to bf16."""

    def rne(f: np.ndarray) -> np.ndarray:
        u = f.astype(np.float32).view(np.uint32).astype(np.uint64)
        r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return (r & 0xFFFF).astype(np.uint32)

    wide = rne(x) << 16
    wide = np.where(wide >= 0xFF7F0000, np.uint32(0xFF7F0000), wide)
    signed = wide.view(np.int32)
    signed = np.minimum(signed, np.int32(0x7F7F0000))
    big = (signed.view(np.uint32) >> 16).astype(np.uint16)
    rest = (x.astype(np.float32) - signed.view(np.float32)).astype(np.float32)
    small = rne(rest).astype(np.uint16)
    return big, small


def image_reference(x: np.ndarray, group: int) -> np.ndarray:
    """The uint16 pre-split image of ``x`` for chunks of ``group``."""
    big, small = split_reference(x)
    n = x.size
    out = np.empty(2 * n, dtype=np.uint16)
    chunks = n // group
    out.reshape(chunks, 2, group)[:, 0, :] = big.reshape(chunks, group)
    out.reshape(chunks, 2, group)[:, 1, :] = small.reshape(chunks, group)
    return out


class SpecTest(unittest.TestCase):
    def test_default_is_valid(self):
        Tf32PresplitSpec().validate()

    def test_rejections(self):
        for kw in (
            dict(group=3),
            dict(vec=3),
            dict(group=4, vec=2),
            dict(group=8, vec=8),
            dict(block_size=96),
        ):
            with self.subTest(**kw), self.assertRaises(ValueError):
                Tf32PresplitSpec(**kw).validate()

    def test_name_tags_group_and_vec(self):
        self.assertEqual(
            Tf32PresplitSpec(group=2, vec=4).kernel_name(),
            "conv_tf32_presplit_g2_v4_b256",
        )

    def test_vec_chooser(self):
        self.assertEqual(tf32_presplit_vec(1024, 4), 4)
        self.assertEqual(tf32_presplit_vec(1024, 1), 4)
        self.assertEqual(tf32_presplit_vec(6, 1), 2)
        self.assertEqual(tf32_presplit_vec(6, 2), 2)
        self.assertEqual(tf32_presplit_vec(7, 1), 1)
        with self.assertRaises(ValueError):
            tf32_presplit_vec(6, 4)
        self.assertEqual(tf32_presplit_spec_for(12, 4), Tf32PresplitSpec(4, 4))

    def test_image_bytes_are_the_tensor_bytes_aligned(self):
        self.assertEqual(tf32_presplit_image_nbytes(64), 256)
        self.assertEqual(tf32_presplit_image_nbytes(65), 512)
        self.assertEqual(tf32_presplit_image_nbytes(1), TF32_PRESPLIT_ALIGN)

    def test_grid(self):
        self.assertEqual(tf32_presplit_grid(Tf32PresplitSpec(), 1), (1, 1, 1))
        self.assertEqual(tf32_presplit_grid(Tf32PresplitSpec(), 1025), (2, 1, 1))

    def test_interleave(self):
        big, small = list("abcd"), list("ABCD")
        self.assertEqual(tf32_presplit_interleave(big, small, 4), list("abcdABCD"))
        self.assertEqual(tf32_presplit_interleave(big, small, 2), list("abABcdCD"))
        self.assertEqual(tf32_presplit_interleave(big, small, 1), list("aAbBcCdD"))

    def test_reference_layout(self):
        x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        img = image_reference(x, 2)
        self.assertEqual(img.tolist(), [0x3F80, 0x4000, 0, 0, 0x4040, 0x4080, 0, 0])

    def test_reference_caps(self):
        big, _ = split_reference(
            np.array([np.inf, -np.inf, 3.4028235e38], dtype=np.float32)
        )
        self.assertEqual(big.tolist(), [0x7F7F, 0xFF7F, 0x7F7F])

    def test_kernel_abi(self):
        spec = Tf32PresplitSpec()
        names = [p.name for p in build_conv_tf32_presplit(spec).params]
        self.assertEqual(names, [s["name"] for s in tf32_presplit_signature(spec)])


def _device_arch() -> str:
    if not _HAS_TORCH:
        return ""
    try:
        from rocke.runtime.hip_module import get_device_arch

        return get_device_arch().split(":", 1)[0]
    except Exception:  # pragma: no cover - no device
        return ""


_DEVICE_ARCH = _device_arch()


def _gpu_skip() -> str:
    if not _HAS_TORCH:
        return "torch not importable"
    if _DEVICE_ARCH != "gfx950":
        return (
            f"TF32 pre-split numerics run on gfx950; device is {_DEVICE_ARCH or 'none'}"
        )
    return ""


def run_presplit(x: np.ndarray, spec: Tf32PresplitSpec) -> np.ndarray:
    """The uint16 pre-split image the kernel writes for ``x`` (fp32)."""
    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    art = compile_kernel(build_conv_tf32_presplit(spec), arch="gfx950")
    launcher = KernelLauncher(
        hsaco=art.hsaco,
        kernel_name=art.kernel_name,
        signature=tf32_presplit_signature(spec),
    )
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty(2 * x.size, dtype=np.uint16)
    ws_bytes = tf32_presplit_image_nbytes(x.size)
    rt = Runtime()
    src, ws = rt.alloc(x.nbytes), rt.alloc(ws_bytes)
    try:
        rt.memcpy_h2d(src, (ctypes.c_uint8 * x.nbytes).from_buffer(x), x.nbytes)
        rt.memset(ws, 0x7F, ws_bytes)
        launcher(
            {
                "x_ptr": int(src),
                "ws_ptr": int(ws),
                "elems": x.size,
                "x_bytes": x.nbytes,
                "ws_bytes": ws_bytes,
            },
            config=LaunchConfig(
                grid=tf32_presplit_grid(spec, x.size),
                block=(spec.block_size, 1, 1),
                fence=True,
            ),
        )
        rt.memcpy_d2h((ctypes.c_uint8 * out.nbytes).from_buffer(out), ws, out.nbytes)
    finally:
        rt.free(src)
        rt.free(ws)
    return out


def special_values(n: int, seed: int = 0) -> np.ndarray:
    """``n`` fp32 values over a wide exponent range, with the split's edge
    cases (zeros, infinities, the largest finite values, round-to-even ties)."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(n) * np.exp2(rng.integers(-60, 60, n))).astype(np.float32)
    edge = np.array(
        [
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            3.4028235e38,
            -3.4028235e38,
            1.00390625,
            1.01171875,
            -1.00390625,
            65504.0,
            1.0e-30,
            -1.0e-30,
        ],
        dtype=np.float32,
    )
    x[: edge.size] = edge
    return x


@unittest.skipIf(_gpu_skip(), _gpu_skip())
class GpuNumericsTest(unittest.TestCase):
    def test_image_matches_the_reference_split(self):
        for group in (1, 2, 4):
            for n in (4096 + 4, 4 * 1000 + group * 3):
                spec = tf32_presplit_spec_for(n, group)
                with self.subTest(group=group, n=n, vec=spec.vec):
                    x = special_values(n, seed=group)
                    got = run_presplit(x, spec)
                    np.testing.assert_array_equal(got, image_reference(x, group))

    def test_every_vec_writes_every_element(self):
        n = 3 * 256 * 4 + 4  # a partial last block for every width
        for group, vec in ((1, 1), (1, 2), (2, 2), (2, 4), (4, 4)):
            spec = Tf32PresplitSpec(group=group, vec=vec)
            with self.subTest(group=group, vec=vec):
                x = special_values(n, seed=vec)
                np.testing.assert_array_equal(
                    run_presplit(x, spec), image_reference(x, group)
                )


if __name__ == "__main__":
    unittest.main()
