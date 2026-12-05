# SPDX-License-Identifier: MIT
"""Extract tile reads from a bounded, straight-line rocKE scalar kernel."""

from ..core.ir import I32, PtrType
from .distributed import Local, Tile, Unavailable


def indexed_rows(kernel, *, ranks, lanes, words_per_tile):
    """Bind one workgroup per rank over a compact rank-major i32 input and a lane-major output.

    Kernel arguments are (distinct global input and output arrays, i32 rank). Each
    active x lane stores one result at its lane index. The shape binding specifies
    extents only. The input peers and tile indices are inferred from the actual loads.
    """

    def compile_reads(op, layouts):
        if (
            ranks < 1
            or lanes not in range(1025)
            or words_per_tile <= 0
            or len(op.inputs) != 1
            or len(op.outputs) != 1
        ):
            raise Unavailable(
                "scalar row launch or layout requires another footprint rule"
            )
        ptr = PtrType(I32, "global")
        if [p.type for p in kernel.params] != [ptr, ptr, I32]:
            raise Unavailable(
                "scalar row kernel needs input, output and rank parameters"
            )
        src, dst, rank_arg = ("%" + p.name for p in kernel.params)
        catalog = [[] for _ in range(ranks)]
        for tile in layouts[op.inputs[0]]:
            if tile.rank not in range(ranks):
                raise Unavailable("bound launch and input communicator disagree")
            catalog[tile.rank].append(tile)
        for rank, tiles in enumerate(catalog):
            # This binding declares lexicographic key order as the physical layout.
            tiles.sort(key=lambda t: t.key)
            for lane in range(lanes):
                indices = {rank_arg: rank}
                reads = {}
                writes = 0
                for ins in kernel.body.ops:
                    tag = ins.name
                    values = [indices.get(v.name) for v in ins.operands]
                    if ins.regions:
                        raise Unavailable("scalar footprint needs straight-line code")
                    if tag == "gpu.thread_id" and ins.attrs.get("axis") == "x":
                        value = lane
                    elif tag == "arith.constant" and ins.result.type == I32:
                        value = ins.attrs["value"]
                    elif tag in (
                        "arith.add",
                        "arith.sub",
                        "arith.mul",
                        "arith.div",
                        "arith.mod",
                    ):
                        a, b = values
                        value = None
                        if a is not None and b is not None:
                            if min(a, b) < 0 or (
                                b == 0 and tag in ("arith.div", "arith.mod")
                            ):
                                raise Unavailable(
                                    "index needs a signed or zero-divisor proof"
                                )
                            if tag == "arith.add":
                                value = a + b
                            elif tag == "arith.sub":
                                value = a - b
                            elif tag == "arith.mul":
                                value = a * b
                            elif tag == "arith.div":
                                value = a // b
                            else:
                                value = a % b
                    elif (
                        tag == "memref.global_load_typed"
                        and ins.operands[0].name == src
                        and ins.result.type == I32
                    ):
                        index = values[1]
                        if (
                            index is None
                            or not 0 <= index < len(tiles) * words_per_tile
                        ):
                            raise Unavailable(
                                "load address depends on data or lies outside the bound input"
                            )
                        reads[tiles[index // words_per_tile]] = None
                        value = None
                    elif (
                        tag == "memref.global_store_typed"
                        and ins.operands[0].name == dst
                    ):
                        if values[1] != lane or ins.operands[2].type != I32:
                            raise Unavailable(
                                "output store needs a different layout certificate"
                            )
                        writes += 1
                        continue
                    elif tag == "cf.return" and ins is kernel.body.ops[-1]:
                        continue
                    else:
                        raise Unavailable(f"no scalar footprint rule for {tag}")
                    if value is not None and not 0 <= value < 2**31:
                        raise Unavailable("index exceeds the proved signed i32 range")
                    indices[ins.result.name] = value
                if writes != 1:
                    raise Unavailable("each lane must write exactly one output")
                yield Tile(op.outputs[0], rank, (lane,)), tuple(reads), 4

    return Local(compile_reads, uniform_input_bytes=words_per_tile * 4)
