# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Launch, check and time the conv block kernels on the device.

One :class:`Bench` per (block, config): the same device buffers for every
arm, a numeric check of every arm before and after its timing, and the
arms timed in rounds of a mirrored order (the order of
:func:`benchmarks.common.attention_dense_strided_ab.order_schedule`) with
:func:`rocke.runtime.time_launches`, the "block" protocol: one event pair
around ``iters`` back-to-back launches. Block timings are only ever compared
with block timings of the same run.

The numeric checks are exact: operand data for the checksum kernels is
random bits moved unchanged, and for the MFMA kernels small integers, so
every partial sum is an integer fp32 (and fp16 / bf16) represents exactly.
A check declares its input element type and a tolerance of zero.
"""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from rocke.numeric import storage

from benchmarks.common.attention_dense_strided_ab import (
    order_schedule,
    round_up_rounds,
)

from .block_kernels import ARG_NAMES, MFMA_PEAK_UNROLL
from .config import ACCESS_BYTES, Geometry

__all__ = [
    "Arm",
    "Bench",
    "Workload",
    "check_output",
    "host_inputs",
    "output_bytes",
    "plan_workload",
    "settled_sample",
]

# Workgroups along M and N of the default grid: enough to keep every compute
# unit of the device busy for the whole launch.
DEFAULT_WGS = (32, 16)

# K tiles of the tile_load workload. The K extent is kept short so A and B
# stay cache resident: the block then times the loader's own instruction
# stream and LDS traffic rather than the memory's read rate.
LOAD_K_TILES = 4

# Repetitions of the first calibration launch, and the most a launch may run.
CALIBRATION_REPS = 16
MAX_REPS = 1 << 20

# Warmup chunks before a sample: until two agree to this, at most this many.
SETTLE_TOLERANCE = 0.01
SETTLE_CHUNKS = 12

# A launch at half the repetitions must take this share of the full one, or
# the timed loop is not what the launch spends its time in (the compiler
# folded the loop, or the launch itself dominates).
LOOP_SHARE = (0.40, 0.62)


def settled_sample(fn: Callable[[], None], iters: int) -> float:
    """Mean device time of ``fn`` in microseconds over ``iters`` back-to-back
    calls, taken once the device has settled into ``fn``'s load.

    The device's clocks follow the load of the last tens of milliseconds, so
    the kernel timed before an arm leaks into its sample when the two draw
    different power: a cheap arm leaves the device fast for the next one.
    Short chunks of calls run first until two in a row agree to
    :data:`SETTLE_TOLERANCE` (at most :data:`SETTLE_CHUNKS`); arms of equal
    load settle in two.
    """
    from rocke.runtime import time_launches

    chunk = max(2, iters // 4)
    last = time_launches(fn, warmup=1, iters=chunk)
    for _ in range(SETTLE_CHUNKS - 1):
        now = time_launches(fn, warmup=0, iters=chunk)
        settled = abs(now - last) <= SETTLE_TOLERANCE * last
        last = now
        if settled:
            break
    return time_launches(fn, warmup=0, iters=iters) * 1e3


@dataclass(frozen=True)
class Arm:
    """One code object to time: a block, its ceiling, or a base arm."""

    label: str
    kind: str
    kernel_name: str
    hsaco: bytes
    signature: tuple[dict[str, str], ...]
    ir_sha256: str | None = None
    tree: str | None = None


@dataclass(frozen=True)
class Workload:
    """Tensor extents, repetition count and launch geometry of one bench."""

    block: str
    M: int
    N: int
    K: int
    reps: int
    grid: tuple[int, int, int]
    threads: int

    def to_json(self) -> dict[str, Any]:
        """The record form."""
        return {
            "M": self.M,
            "N": self.N,
            "K": self.K,
            "reps": self.reps,
            "grid": list(self.grid),
            "threads": self.threads,
        }


def plan_workload(
    block: str,
    geo: Geometry,
    reps: int,
    wgs: tuple[int, int] = DEFAULT_WGS,
    load_k_tiles: int = LOAD_K_TILES,
) -> Workload:
    """The workload of ``block`` for ``reps`` repetitions of its timed loop.

    The operands are one K tile, except for ``tile_load``, whose K extent is
    ``load_k_tiles`` tiles and whose repetitions are passes over it. ``reps``
    is rounded up to a multiple of the peak kernel's unroll factor so a block
    and its ceiling always run the same count.
    """
    reps = -(-max(1, int(reps)) // MFMA_PEAK_UNROLL) * MFMA_PEAK_UNROLL
    M = wgs[0] * geo.tile_m
    N = wgs[1] * geo.tile_n
    K = geo.tile_k * (load_k_tiles if block == "tile_load" else 1)
    return Workload(
        block=block,
        M=M,
        N=N,
        K=K,
        reps=reps,
        grid=(wgs[1], wgs[0], 1),
        threads=geo.threads,
    )


# ---------------------------------------------------------------------
# Host data and references
# ---------------------------------------------------------------------


def host_inputs(
    block: str, geo: Geometry, wl: Workload, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """``A`` (``[M, K]``) and ``B`` (``[N, K]``) as raw 16-bit storage.

    The load and LDS blocks only move bytes, so they get random bits (every
    pattern distinct with high probability, which is what makes a checksum
    tell a misplaced chunk). The MFMA and store blocks get the integers -1,
    0 and 1 in the config's element type.
    """
    rng = np.random.default_rng(seed)
    shapes = ((wl.M, wl.K), (wl.N, wl.K))
    if block in ("tile_load", "lds_handoff"):
        return tuple(rng.integers(0, 1 << 16, s, dtype=np.uint16) for s in shapes)
    dtype = geo.spec.data.dtype_a
    return tuple(
        storage.encode(rng.integers(-1, 2, s).astype(np.float32), dtype).view(np.uint16)
        for s in shapes
    )


def output_bytes(kind: str, geo: Geometry, wl: Workload) -> int:
    """Size of ``D`` for kernel ``kind``."""
    if kind == "tile_load":
        return (wl.M + wl.N) * geo.tile_k * geo.elem_bytes
    if kind in ("load_floor", "lds_handoff", "lds_floor"):
        return wl.grid[0] * wl.grid[1] * wl.threads * ACCESS_BYTES
    if kind in ("mfma_inner", "mfma_peak"):
        return wl.M * wl.N * 4
    if kind in ("epilogue_store", "store_floor"):
        return wl.M * wl.N * geo.elem_bytes
    raise KeyError(kind)


def _chunk_sums(x: np.ndarray, tile_rows: int) -> np.ndarray:
    """Per tile of ``tile_rows`` rows: the sum (mod 2**32) of the dwords at
    each of the four positions of a 16-byte chunk. Shape ``[tiles, 4]``."""
    dwords = np.ascontiguousarray(x).view(np.uint32)
    per_tile = dwords.reshape(x.shape[0] // tile_rows, -1, 4)
    return per_tile.sum(axis=1, dtype=np.uint64).astype(np.uint32)


def _fragment_sums(
    x: np.ndarray,
    geo: Geometry,
    tile_rows: int,
    warps: int,
    warp_idx: np.ndarray,
    mfmas: int,
    atom_rows: int,
    per_lane: int,
) -> np.ndarray:
    """Per tile of ``tile_rows`` rows and per thread: the sum (mod 2**32) of
    the dwords of every MFMA operand fragment the thread's lane holds for
    one K tile, in the canonical lane layout (lane ``t`` holds row
    ``t mod atom_rows`` of each atom, ``per_lane`` columns from
    ``(t div atom_rows) * per_lane``). Shape ``[tiles, threads, 4]``."""
    lane = np.arange(geo.threads) % geo.spec.wave_size
    k_blk = lane // atom_rows
    tiles = x.reshape(x.shape[0] // tile_rows, tile_rows, x.shape[1])
    total = np.zeros((tiles.shape[0], geo.threads, 4), dtype=np.uint64)
    for kk in range(geo.k_atoms):
        cols = (k_blk * per_lane + kk * geo.atom.k)[:, None] + np.arange(per_lane)
        for i in range(mfmas):
            rows = warp_idx * (tile_rows // warps) + i * atom_rows + lane % atom_rows
            frag = np.ascontiguousarray(tiles[:, rows[:, None], cols])
            total += (
                frag.view(np.uint32)
                .reshape(tiles.shape[0], geo.threads, -1, 4)
                .sum(axis=2, dtype=np.uint64)
            )
    return (total & 0xFFFFFFFF).astype(np.uint32)


def _values(x: np.ndarray, dtype: str) -> np.ndarray:
    """fp64 values of raw 16-bit storage ``x`` holding ``dtype``."""
    return storage.decode(x.view(storage.host_dtype(dtype)), dtype).astype(np.float64)


def _warp_sums(x: np.ndarray, atoms: int, atom: int) -> np.ndarray:
    """``x`` with every row replaced by the sum, over the ``atoms`` atom
    positions of its warp, of the rows at its place in the atom."""
    rows, cols = x.shape
    per_warp = x.reshape(rows // (atoms * atom), atoms, atom, cols).sum(axis=1)
    return np.repeat(per_warp[:, None], atoms, axis=1).reshape(rows, cols)


def check_output(
    kind: str,
    geo: Geometry,
    wl: Workload,
    A: np.ndarray,
    B: np.ndarray,
    out: np.ndarray,
) -> dict[str, Any]:
    """Compare a kernel's ``D`` (raw bytes ``out``) with its reference.

    Returns ``{"pass": bool, "mismatches": int, "elements": int, "what":
    str}``. Every comparison is exact (tolerance 0) at the input element
    type named in ``"dtype"``.
    """
    dtype = geo.spec.data.dtype_a
    atom = geo.atom
    if kind == "tile_load":
        want = np.concatenate(
            [A[:, wl.K - geo.tile_k :].ravel(), B[:, wl.K - geo.tile_k :].ravel()]
        )
        got = out.view(np.uint16)
        what = "last K tile of A and B as left in LDS, bit for bit"
    elif kind == "lds_handoff":
        warp = np.arange(geo.threads) // geo.spec.wave_size
        warps_m, warps_n = geo.spec.warp_m, geo.spec.warp_n
        sum_a = _fragment_sums(
            A,
            geo,
            geo.tile_m,
            warps_m,
            warp // warps_n,
            geo.mfmas_m,
            atom.m,
            atom.a_per_lane,
        ).astype(np.uint64)
        sum_b = _fragment_sums(
            B,
            geo,
            geo.tile_n,
            warps_n,
            warp % warps_n,
            geo.mfmas_n,
            atom.n,
            atom.b_per_lane,
        ).astype(np.uint64)
        want = ((wl.reps * (sum_a[:, None] + sum_b[None, :])) & 0xFFFFFFFF).astype(
            np.uint32
        )
        got = out.view(np.uint32).reshape(wl.grid[1], wl.grid[0], wl.threads, 4)
        what = "per-thread sum of the operand fragments its lanes read from LDS"
    elif kind in ("load_floor", "lds_floor"):
        sum_a = _chunk_sums(A, geo.tile_m).astype(np.uint64)
        sum_b = _chunk_sums(B, geo.tile_n).astype(np.uint64)
        if kind == "load_floor":
            wa = wb = wl.reps
            what = "per-workgroup sum of every dword of A and B read"
        else:
            wa = wl.reps * geo.spec.warp_n
            wb = wl.reps * geo.spec.warp_m
            what = "per-workgroup sum of every operand fragment read from LDS"
        want = ((wa * sum_a[:, None, :] + wb * sum_b[None, :, :]) & 0xFFFFFFFF).astype(
            np.uint32
        )
        per_thread = out.view(np.uint32).reshape(wl.grid[1], wl.grid[0], wl.threads, 4)
        got = per_thread.sum(axis=2, dtype=np.uint64).astype(np.uint32)
    elif kind in ("mfma_inner", "mfma_peak"):
        a, b = _values(A, dtype), _values(B, dtype)
        if kind == "mfma_inner":
            want = wl.reps * (a @ b.T)
            what = "reps * A @ B.T in fp32"
        else:
            want = wl.reps * (
                _warp_sums(a, geo.mfmas_m, atom.m)
                @ _warp_sums(b, geo.mfmas_n, atom.n).T
            )
            what = "reps * (A summed per warp) @ (B summed per warp).T in fp32"
        got = out.view(np.float32).reshape(wl.M, wl.N).astype(np.float64)
    elif kind == "epilogue_store":
        want = _values(A, dtype) @ _values(B, dtype).T
        got = _values(out.view(np.uint16), dtype).reshape(wl.M, wl.N)
        what = "A @ B.T in the output type"
    elif kind == "store_floor":
        want = np.ones((wl.M, wl.N))
        got = _values(out.view(np.uint16), dtype).reshape(wl.M, wl.N)
        what = "1.0 in every element"
    else:
        raise KeyError(kind)
    bad = int(np.count_nonzero(got != want))
    return {
        "pass": bad == 0,
        "mismatches": bad,
        "elements": int(np.asarray(want).size),
        "what": what,
        "dtype": dtype,
        "tolerance": 0.0,
    }


# ---------------------------------------------------------------------
# Device side
# ---------------------------------------------------------------------


def _u8(a: np.ndarray):
    return (ctypes.c_uint8 * a.nbytes).from_buffer(a)


@dataclass
class Bench:
    """Device buffers and bound launches of one (block, config)."""

    block: str
    geo: Geometry
    arms: Sequence[Arm]
    seed: int = 0
    wgs: tuple[int, int] = DEFAULT_WGS
    load_k_tiles: int = LOAD_K_TILES
    _rt: Any = None
    _launchers: dict[str, Any] = field(default_factory=dict)
    _bufs: dict[str, tuple[int, int]] = field(default_factory=dict)
    _wl: Workload | None = None
    _host: tuple[np.ndarray, np.ndarray] | None = None

    def __post_init__(self) -> None:
        from rocke.runtime import Runtime
        from rocke.runtime.launcher import KernelLauncher

        self._rt = Runtime()
        for arm in self.arms:
            self._launchers[arm.label] = KernelLauncher(
                hsaco=arm.hsaco,
                kernel_name=arm.kernel_name,
                signature=list(arm.signature),
            )

    # ---- buffers ----

    def _free(self) -> None:
        for ptr, _ in self._bufs.values():
            self._rt.free(ptr)
        self._bufs.clear()

    def close(self) -> None:
        """Drain the device, then free the buffers and unload the kernels."""
        self._rt.sync()
        self._free()
        for launcher in self._launchers.values():
            launcher.unload()
        self._launchers.clear()

    def prepare(self, reps: int) -> Workload:
        """(Re)build the workload for ``reps``: host data from the seed,
        device buffers for the inputs and one output buffer per arm."""
        self._rt.sync()
        self._free()
        wl = plan_workload(self.block, self.geo, reps, self.wgs, self.load_k_tiles)
        A, B = host_inputs(self.block, self.geo, wl, self.seed)
        for name, host in (("A", A), ("B", B)):
            ptr = self._rt.alloc(host.nbytes)
            self._rt.memcpy_h2d(ptr, _u8(host), host.nbytes)
            self._bufs[name] = (ptr, host.nbytes)
        for arm in self.arms:
            nbytes = output_bytes(arm.kind, self.geo, wl)
            self._bufs[f"D:{arm.label}"] = (self._rt.alloc(nbytes), nbytes)
        self._wl, self._host = wl, (A, B)
        return wl

    @property
    def workload(self) -> Workload:
        if self._wl is None:
            raise RuntimeError("Bench.prepare() has not run")
        return self._wl

    # ---- launches ----

    def _values(self, arm: Arm, reps: int | None = None) -> dict[str, int]:
        wl = self.workload
        d_ptr, d_bytes = self._bufs[f"D:{arm.label}"]
        vals = (
            self._bufs["A"][0],
            self._bufs["B"][0],
            d_ptr,
            self._bufs["A"][1],
            self._bufs["B"][1],
            d_bytes,
            wl.M,
            wl.N,
            wl.K,
            wl.reps if reps is None else reps,
        )
        return dict(zip(ARG_NAMES, vals))

    def launch_fn(self, arm: Arm, reps: int | None = None) -> Callable[[], None]:
        """A closure issuing one launch of ``arm`` on the current workload
        (``reps`` overrides the repetition count; no buffer depends on it)."""
        from rocke.runtime.launcher import LaunchConfig

        launcher = self._launchers[arm.label]
        values = self._values(arm, reps)
        wl = self.workload
        config = LaunchConfig(grid=wl.grid, block=(wl.threads, 1, 1), fence=True)
        return lambda: launcher(values, config=config)

    def check(self, arm: Arm) -> dict[str, Any]:
        """Run ``arm`` once on a poisoned output and compare with the
        reference. The result carries a hash of the output bytes."""
        wl = self.workload
        d_ptr, d_bytes = self._bufs[f"D:{arm.label}"]
        self._rt.memset(d_ptr, 0xA5, d_bytes)
        self.launch_fn(arm)()
        self._rt.sync()
        out = np.empty(d_bytes, dtype=np.uint8)
        self._rt.memcpy_d2h(_u8(out), d_ptr, d_bytes)
        result = check_output(arm.kind, self.geo, wl, *self._host, out)
        result["output_sha256"] = hashlib.sha256(out.tobytes()).hexdigest()
        return result

    def time_once(
        self, arm: Arm, iters: int, warmup: int = 1, reps: int | None = None
    ) -> float:
        """Mean device time of one launch of ``arm`` in microseconds."""
        from rocke.runtime import time_launches

        ms = time_launches(self.launch_fn(arm, reps), warmup=warmup, iters=iters)
        return ms * 1e3

    def calibrate(self, arm: Arm, target_ms: float, prime: int = 20) -> Workload:
        """Grow the repetition count until one launch of ``arm`` takes about
        ``target_ms``, so the timed loop, not the launch, is what is timed.
        ``prime`` launches come first: the device's clocks ramp over the
        first milliseconds of work, and a count sized during the ramp would
        be too small."""
        if self._wl is None:
            self.prepare(CALIBRATION_REPS)
        reps = self.workload.reps
        self.time_once(arm, iters=prime, warmup=0, reps=reps)
        for _ in range(8):
            us = self.time_once(arm, iters=3, warmup=2, reps=reps)
            if us >= 0.8 * target_ms * 1e3 or reps >= MAX_REPS:
                break
            scale = min(16.0, max(1.25, 1.05 * target_ms * 1e3 / max(us, 1.0)))
            reps = min(MAX_REPS, int(reps * scale))
        reps = -(-reps // (2 * MFMA_PEAK_UNROLL)) * (2 * MFMA_PEAK_UNROLL)
        self._wl = replace(self.workload, reps=reps)
        return self._wl

    def loop_share(self, arm: Arm, iters: int = 5, pairs: int = 3) -> dict[str, Any]:
        """Whether ``arm``'s time is its timed loop: a launch at half the
        repetitions against a full one (see :data:`LOOP_SHARE`), as the
        median of ``pairs`` alternating measurements."""
        reps = self.workload.reps
        shares = []
        for _ in range(pairs):
            full = self.time_once(arm, iters=iters, warmup=2)
            half = self.time_once(arm, iters=iters, warmup=2, reps=reps // 2)
            shares.append(half / full)
        share = sorted(shares)[len(shares) // 2]
        return {
            "half_over_full": share,
            "pass": LOOP_SHARE[0] <= share <= LOOP_SHARE[1],
        }

    def measure(
        self,
        rounds: int,
        sample_ms: float,
        prime: int = 20,
    ) -> list[dict[str, Any]]:
        """Time every arm in ``rounds`` mirrored rounds.

        Each sample is the mean of enough back-to-back launches to fill about
        ``sample_ms``. The first arm is launched ``prime`` times beforehand to
        bring the device's clocks up (see ``batched_timing.prime_device``).
        Returns ``{"round", "pos", "arm", "us"}`` records.
        """
        labels = [arm.label for arm in self.arms]
        by_label = {arm.label: arm for arm in self.arms}
        rounds = round_up_rounds(rounds, len(labels))
        iters = {}
        for arm in self.arms:
            us = self.time_once(arm, iters=3, warmup=2)
            iters[arm.label] = max(2, min(200, int(sample_ms * 1e3 / max(us, 1.0))))
        self.time_once(self.arms[0], iters=prime, warmup=0)
        out = []
        for r, order in enumerate(order_schedule(labels, rounds)):
            for pos, label in enumerate(order):
                us = settled_sample(self.launch_fn(by_label[label]), iters[label])
                out.append({"round": r, "pos": pos, "arm": label, "us": us})
        return out
