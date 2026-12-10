# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Grid atoms (A7): the tile order of the workgroups and the wave layout (AICK-3607, WP6).

`BlockMap` maps the workgroup id to the `(tile_m, tile_n)` index of the output tile it computes.
It is the tile order of the four baseline GEMM kernels:

1. `pid = block_id_y * tiles_n + block_id_x`.
2. XCD remap: the hardware sends consecutive workgroups to different compute dies (XCDs). When the
   tile count is a multiple of the XCD count, `pid = (pid % xcds) * (total / xcds) + pid / xcds`
   gives each die a contiguous range of tiles, so the tiles of one die share operand rows in its L2.
   The XCD count comes from `DeviceProfile`; the kernel holds no die count.
3. Grouped order: `group_m` tile rows form a group, which the workgroups walk column by column.
   `group_m = 0` keeps the launch order (`block_id_y`, `block_id_x`).

`WaveGrid` maps the thread id to `(wave, lane, wave_m, wave_n)` for `waves_m x waves_n` waves. It also
gives the first row of a wave (`offset`) and the wave-role test (`uniform`, `role_test`).

Both have a host-side form (`tile_of`, `coords`) for tests and models, and an IR form (`emit`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from .device import DeviceProfile

__all__ = ["BlockMap", "WaveGrid", "HeadTileMap", "WaveLanes", "Lanes"]


@dataclass(frozen=True)
class BlockMap:
    """Tile order for a `tiles_m x tiles_n` grid of output tiles.

    **group_m** is the number of tile rows per group (0: launch order).
    **device** gives the XCD count for the remap.
    """

    tiles_m: int
    tiles_n: int
    group_m: int
    device: DeviceProfile

    def __post_init__(self) -> None:
        if self.tiles_m < 1 or self.tiles_n < 1:
            raise ValueError(
                f"tile grid must be at least 1 x 1, got {self.tiles_m} x {self.tiles_n}"
            )
        if self.group_m < 0:
            raise ValueError(f"group_m must be >= 0, got {self.group_m}")

    @classmethod
    def for_problem(
        cls,
        M: int,
        N: int,
        tile_m: int,
        tile_n: int,
        group_m: int,
        device: DeviceProfile,
    ) -> "BlockMap":
        return cls(-(-M // tile_m), -(-N // tile_n), group_m, device)

    @property
    def total(self) -> int:
        return self.tiles_m * self.tiles_n

    @property
    def xcd_remap(self) -> bool:
        """Whether the remap applies: several dies and a tile count that they divide."""
        xcds = self.device.xcd_count
        return bool(self.group_m) and xcds > 1 and self.total % xcds == 0

    def grid(self) -> Tuple[int, int]:
        """The launch grid `(x, y)`: `(tiles_n, tiles_m)`."""
        return self.tiles_n, self.tiles_m

    # -- host side --------------------------------------------------------------------------------
    def tile_of(self, block_x: int, block_y: int) -> Tuple[int, int]:
        """`(tile_m index, tile_n index)` of the workgroup `(block_x, block_y)`."""
        if not self.group_m:
            return block_y, block_x
        pid = block_y * self.tiles_n + block_x
        if self.xcd_remap:
            xcds = self.device.xcd_count
            pid = (pid % xcds) * (self.total // xcds) + pid // xcds
        width = self.group_m * self.tiles_n
        first_m = (pid // width) * self.group_m
        group_rows = min(self.tiles_m - first_m, self.group_m)
        within = pid % width
        return first_m + within % group_rows, within // group_rows

    def graph(self):
        """The tile order as a coordinate graph: `(block_y, block_x) -> (tile_m, tile_n)` (F12).

        Needs full groups (`tiles_m % group_m == 0`): the last group of a ragged grid has fewer rows,
        and its `mod` by a variable row count has no node kind. `graph_bijective` on the result
        proves that the order is a permutation of the tiles."""
        from .tensor_transforms import (
            inputs,
            make_transform_graph,
            merge,
            outputs,
            unmerge,
        )

        decl = inputs(block_y=self.tiles_m, block_x=self.tiles_n)
        if not self.group_m:
            return make_transform_graph(decl, outputs("block_y", "block_x"))
        if self.tiles_m % self.group_m:
            raise ValueError(
                f"graph: {self.tiles_m} tile rows are not whole groups of {self.group_m}"
            )
        steps = [merge(("block_y", "block_x"), "pid", (self.tiles_m, self.tiles_n))]
        pid = "pid"
        if self.xcd_remap:
            xcds = self.device.xcd_count
            per = self.total // xcds
            steps += [
                unmerge("pid", ("pid_q", "pid_x"), (per, xcds)),
                merge(("pid_x", "pid_q"), "pid_r", (xcds, per)),
            ]
            pid = "pid_r"
        groups = self.tiles_m // self.group_m
        steps += [
            unmerge(pid, ("group", "within"), (groups, self.group_m * self.tiles_n)),
            unmerge("within", ("tile_n", "row"), (self.tiles_n, self.group_m)),
            merge(("group", "row"), "tile_m", (groups, self.group_m)),
        ]
        return make_transform_graph(decl, *steps, outputs("tile_m", "tile_n"))

    # -- IR side ----------------------------------------------------------------------------------
    def emit(self, b: Any) -> Tuple[Any, Any]:
        """IR values `(tile_m index, tile_n index)` of this workgroup."""
        if not self.group_m:
            return b.block_id_y(), b.block_id_x()
        c = b.const_i32
        pid = b.add(b.mul(b.block_id_y(), c(self.tiles_n)), b.block_id_x())
        if self.xcd_remap:
            xcds = self.device.xcd_count
            pid = b.add(
                b.mul(b.mod(pid, c(xcds)), c(self.total // xcds)), b.div(pid, c(xcds))
            )
        width = self.group_m * self.tiles_n
        first_m = b.mul(b.div(pid, c(width)), c(self.group_m))
        group_rows = b.smin(b.sub(c(self.tiles_m), first_m), c(self.group_m))
        within = b.mod(pid, c(width))
        return b.add(first_m, b.mod(within, group_rows)), b.div(within, group_rows)

    def origin(self, b: Any, tile_m: int, tile_n: int) -> Tuple[Any, Any]:
        """IR values of the first row and column of this workgroup's output tile."""
        tm, tn = self.emit(b)
        return b.mul(tm, b.const_i32(tile_m)), b.mul(tn, b.const_i32(tile_n))


@dataclass(frozen=True)
class WaveGrid:
    """`waves_m x waves_n` waves of `wave` lanes; wave `w` sits at `(w / waves_n, w % waves_n)`."""

    waves_m: int
    waves_n: int
    wave: int = 64

    @property
    def threads(self) -> int:
        return self.waves_m * self.waves_n * self.wave

    def coords(self, tid: int) -> Tuple[int, int, int, int]:
        w, lane = divmod(tid, self.wave)
        return w, lane, w // self.waves_n, w % self.waves_n

    def emit(self, b: Any, tid: Any) -> Tuple[Any, Any, Any, Any]:
        """IR values `(wave, lane, wave_m, wave_n)` of thread `tid`."""
        c = b.const_i32
        wave = b.div(tid, c(self.wave))
        lane = b.mod(tid, c(self.wave))
        return wave, lane, b.div(wave, c(self.waves_n)), b.mod(wave, c(self.waves_n))

    @staticmethod
    def offset(b: Any, index: Any, extent: int, base: Any = None) -> Any:
        """`base + index * extent` as IR: the first row (or column) of wave `index` along an axis
        where each wave owns `extent` rows. Without `base` the offset alone."""
        off = b.mul(index, b.const_i32(extent))
        return off if base is None else b.add(base, off)

    @staticmethod
    def uniform(b: Any, wave: Any) -> Any:
        """The wave index as a wave-uniform (scalar) value, for role tests."""
        return b.readfirstlane(wave)

    def role_test(self, b: Any, wave_u: Any, waves: int) -> Optional[Callable[[], Any]]:
        """A function that emits the IR bool `wave < waves` (a fresh compare per call), or `None`
        when every wave has the role. `wave_u` comes from `uniform`."""
        n = self.waves_m * self.waves_n
        if not 1 <= waves <= n:
            raise ValueError(f"a role needs 1 .. {n} waves, got {waves}")
        if waves == n:
            return None
        return lambda: b.cmp_lt(wave_u, b.const_i32(waves))


@dataclass(frozen=True)
class HeadTileMap:
    """Attention grid: workgroup ids to `(query block, query head, batch)` (AICK-3607, F8).

    | `order`          | Grid                  | Decode                                                   |
    |------------------|-----------------------|----------------------------------------------------------|
    | `"qb_minor"`     | `(blocks, Hq, B)`     | `(x, y, z)`                                              |
    | `"bt_hkv_minor"` | `(B, Hq, blocks)`     | head `(y % Hkv) * gqa + y / Hkv`; block `z`; batch `x`   |

    `bt_hkv_minor` puts batch and kv head in the fastest digits, so the XCD round-robin spreads the
    K/V streams over the dies. **reverse** runs the query blocks longest-first: block
    `blocks - 1 - z`. The attention kernels set it for causal masking without a sliding window (their
    `balance` rule); the author passes it. The shape is compile-time.
    """

    order: str
    blocks: int
    heads_q: int
    heads_kv: int
    batch: int
    reverse: bool = False

    ORDERS = ("qb_minor", "bt_hkv_minor")

    def __post_init__(self) -> None:
        if self.order not in self.ORDERS:
            raise ValueError(f"order must be one of {self.ORDERS}, got {self.order!r}")
        if self.heads_kv <= 0 or self.heads_q % self.heads_kv:
            raise ValueError(
                f"{self.heads_q} query heads are not a multiple of {self.heads_kv}"
            )
        if self.reverse and self.order == "qb_minor":
            raise ValueError("reverse is a bt_hkv_minor option")

    @property
    def gqa(self) -> int:
        return self.heads_q // self.heads_kv

    def grid(self) -> Tuple[int, int, int]:
        if self.order == "qb_minor":
            return (self.blocks, self.heads_q, self.batch)
        return (self.batch, self.heads_q, self.blocks)

    def item_of(self, x: int, y: int, z: int) -> Tuple[int, int, int]:
        """Host form of `emit`."""
        if self.order == "qb_minor":
            return x, y, z
        head = (y % self.heads_kv) * self.gqa + y // self.heads_kv
        block = self.blocks - 1 - z if self.reverse else z
        return block, head, x

    def graph(self):
        """The decode as a coordinate graph: block ids `(x, y, z)` -> `(block, head, batch)` (F12).
        Refused with `reverse`: `blocks - 1 - z` needs a negative coefficient, which no node kind
        has."""
        from .tensor_transforms import (
            inputs,
            make_transform_graph,
            merge,
            outputs,
            unmerge,
        )

        if self.reverse:
            raise ValueError(
                "graph: reverse needs a negative coefficient; no node kind has one"
            )
        x, y, z = self.grid()
        decl = inputs(x=x, y=y, z=z)
        if self.order == "qb_minor":
            return make_transform_graph(decl, outputs("x", "y", "z"))
        return make_transform_graph(
            decl,
            unmerge("y", ("y_q", "y_kv"), (self.gqa, self.heads_kv)),
            merge(("y_kv", "y_q"), "head", (self.heads_kv, self.gqa)),
            outputs("z", "head", "x"),
        )

    def emit(self, b: Any, runtime: Optional[dict] = None) -> Tuple[Any, Any, Any]:
        """`(block, head, batch)` as IR values from the block ids.

        **runtime** replaces the build-time extents by IR values when the kernel takes the shape as
        kernel parameters: keys `heads_kv`, `gqa`, `blocks` (any subset). The fields of the map then
        give the launch grid only."""
        rt = runtime or {}
        x, y, z = b.block_id_x(), b.block_id_y(), b.block_id_z()
        if self.order == "qb_minor":
            return x, y, z
        c = b.const_i32
        hkv = rt.get("heads_kv", c(self.heads_kv))
        gqa = rt.get("gqa", c(self.gqa))
        blocks = rt.get("blocks", c(self.blocks))
        head = b.add(b.mul(b.mod(y, hkv), gqa), b.div(y, hkv))
        block = b.sub(b.sub(blocks, c(1)), z) if self.reverse else z
        return block, head, x

    @staticmethod
    def ratio(b: Any, heads_q: Any, heads_kv: Any) -> Any:
        """Query heads per kv head (IR value): `heads_q / heads_kv`."""
        return b.div(heads_q, heads_kv)

    @staticmethod
    def block_count(b: Any, seq: Any, block_queries: int) -> Any:
        """The number of query blocks of a sequence of `seq` tokens (IR value): `ceil(seq / block)`."""
        c = b.const_i32
        return b.div(b.add(seq, c(block_queries - 1)), c(block_queries))

    @staticmethod
    def query_origin(
        b: Any, block: Any, wave: Any, block_queries: int, wave_rows: int
    ) -> Any:
        """The first query token of wave `wave` of query block `block`."""
        c = b.const_i32
        return b.add(b.mul(block, c(block_queries)), b.mul(wave, c(wave_rows)))

    def kv_head(self, b: Any, head: Any, gqa: Any = None) -> Any:
        """The kv head of query head `head`: `head / gqa` (`gqa`: an IR value, default the constant)."""
        return b.div(head, b.const_i32(self.gqa) if gqa is None else gqa)


@dataclass(frozen=True)
class Lanes:
    """The ids of one thread (IR values): `wave`, `lane` in the wave, `lane_m` (`lane % half`),
    `lane_h` (`lane // half`) and `d_base` (`lane_h * half_cols`)."""

    wave: Any
    lane: Any
    lane_m: Any
    lane_h: Any
    d_base: Any

    def token(self, b: Any, origin: Any) -> Any:
        """The token of this lane: `origin + lane_m` (one query per lane in the transposed layout)."""
        return b.add(origin, self.lane_m)


@dataclass(frozen=True)
class WaveLanes:
    """Thread id to `Lanes` for a 32 x 32 MMA layout (F8). A wave holds two halves of 32 lanes; the
    lane half picks `half_cols` of the K elements of an MMA step (4 for K = 8, 8 for K = 16).
    """

    half_cols: int
    half: int = 32
    wave_size: int = 64

    def emit(self, b: Any, tid: Any) -> Lanes:
        c = b.const_i32
        wave = b.div(tid, c(self.wave_size))
        lane = b.mod(tid, c(self.wave_size))
        lane_m = b.mod(lane, c(self.half))
        lane_h = b.div(lane, c(self.half))
        return Lanes(wave, lane, lane_m, lane_h, b.mul(lane_h, c(self.half_cols)))
