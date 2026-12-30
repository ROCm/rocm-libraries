# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the integer part of a kernel's IR for one thread, on the host (no GPU).

The dense attention tests check addresses on the IR: which rows a K/V load reaches,
which slab a work item moves to, which bytes the strided and packed bodies read. A
:class:`IntegerThread` evaluates the integer Values of one thread of one workgroup
(kernel parameters, block and thread ids, the loop induction variables being
walked and the integer ops between them), and :func:`path_walk` runs a region along
the ops a test asks for, with each ``scf.for`` at its real trip count. Anything
else on an address path fails with its op name, so a walk never guesses.
"""

from __future__ import annotations

import operator

__all__ = ["WAVE_LANES", "IntegerThread", "base_pointer", "path_walk", "walk_ops"]

WAVE_LANES = 64
_U32 = 0xFFFFFFFF


def walk_ops(region):
    """Every op of ``region`` and of the regions nested in it, in program order."""
    for op in region.ops:
        yield op
        for inner in op.regions:
            yield from walk_ops(inner)


def base_pointer(pointer):
    """The kernel parameter ``pointer`` is, or the one it is moved from by a
    ``tile.global_ptr_add`` (a strided body bounds the slab, not the whole tensor)."""
    while pointer.op is not None and pointer.op.name == "tile.global_ptr_add":
        pointer = pointer.op.operands[0]
    return pointer


def _sdiv(a, b):
    """i32 ``sdiv``: the quotient rounded toward zero."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


_INT_OPS = {
    "arith.add": operator.add,
    "arith.sub": operator.sub,
    "arith.mul": operator.mul,
    "arith.div": _sdiv,
    "arith.mod": lambda a, b: a - b * _sdiv(a, b),
    "arith.and": operator.and_,
    "arith.or": operator.or_,
    "arith.shl": operator.lshift,
    "arith.lshr": lambda a, b: (a & _U32) >> b,
    "arith.umul_hi_i32": lambda a, b: ((a & _U32) * (b & _U32)) >> 32,
    "arith.smax": max,
    "arith.smin": min,
    "arith.xor": operator.xor,
}
_PREDICATES = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
    "ne": operator.ne,
    "ult": lambda a, b: (a & _U32) < (b & _U32),
}


class IntegerThread:
    """The integer Values of one thread of one workgroup: kernel parameters, block
    and thread ids, the induction variables of the loops being walked, and the
    integer ops between them. Anything else on an address path fails the test with
    its op name, so the walk never guesses."""

    def __init__(self, params, block, tid):
        self._params, self._block, self._tid = params, block, tid
        self._ivs = {}
        self._memo = {}
        self._other_memo = {}

    def set_iv(self, loop, value):
        self._ivs[id(loop)] = value
        self._memo.clear()
        if self._other_memo:
            self._other_memo.clear()

    def value(self, v, tid=None):
        if tid is None or tid == self._tid:
            key = id(v)
            memo = self._memo
            res = memo.get(key)
            if res is None:
                res = self._compute(v, self._tid)
                memo[key] = res
            return res
        key = (id(v), tid)
        memo = self._other_memo
        res = memo.get(key)
        if res is None:
            res = self._compute(v, tid)
            memo[key] = res
        return res

    def _compute(self, v, tid):
        op = v.op
        if op is None:
            assert v.name in self._params, f"address reads parameter {v.name}"
            return self._params[v.name]
        name = op.name
        if name == "arith.constant":
            return op.attrs["value"]
        operands = op.operands
        if name == "arith.add":
            return self.value(operands[0], tid) + self.value(operands[1], tid)
        if name == "arith.mul":
            return self.value(operands[0], tid) * self.value(operands[1], tid)
        if name == "arith.zext":
            return self.value(operands[0], tid) & _U32
        fn = _INT_OPS.get(name)
        if fn is not None:
            return fn(self.value(operands[0], tid), self.value(operands[1], tid))
        if name == "scf.for":
            assert v.name == op.attrs["iv"], f"address reads loop-carried {v.name}"
            return self._ivs[id(op)]
        if name == "gpu.thread_id":
            return tid
        if name == "gpu.block_id":
            return self._block["xyz".index(op.attrs["axis"])]
        if name == "tile.lane_id":
            return tid % WAVE_LANES
        if name == "tile.readfirstlane":
            # The value of the wave's first lane.
            return self.value(operands[0], tid - tid % WAVE_LANES)
        if name == "tile.pin_sgpr":
            return self.value(operands[0], tid)
        if name == "arith.cmp":
            return _PREDICATES[op.attrs["pred"]](
                self.value(operands[0], tid), self.value(operands[1], tid)
            )
        if name == "arith.select":
            return (
                self.value(operands[1], tid)
                if self.value(operands[0], tid)
                else self.value(operands[2], tid)
            )
        raise AssertionError(f"address computes {name} ({v.name})")


def path_walk(wanted, what):
    """``walk(region, thread, visit)``: one thread's run of ``region`` along the ops
    ``wanted`` accepts. Each ``scf.for`` that holds one runs its real trip count, an
    ``scf.if`` (a then region only; rocKE spells an if/else ``scf.if_else``) runs
    when its condition holds, and ``visit(op, thread, loops)`` sees each accepted op,
    ``loops`` naming the iterations around it. Any other op that holds one fails,
    naming ``what``, so the walk never skips one."""
    on_path = {}

    def ops_to_walk(region):
        """``(op, is_wanted)`` pairs of ``region`` that ``wanted`` accepts or that hold one."""
        rid = id(region)
        cached = on_path.get(rid)
        if cached is None:
            cached = []
            for op in region.ops:
                if wanted(op):
                    cached.append((op, True))
                elif any(ops_to_walk(r) for r in op.regions):
                    cached.append((op, False))
            on_path[rid] = cached
        return cached

    def walk(region, thread, visit, loops=()):
        for op, is_wanted in ops_to_walk(region):
            if is_wanted:
                visit(op, thread, loops)
            elif op.name == "scf.for":
                ops = op.operands
                lo = thread.value(ops[0])
                hi = thread.value(ops[1])
                step = thread.value(ops[2])
                body = op.regions[0]
                oid = id(op)
                for i in range(lo, hi, step):
                    thread.set_iv(op, i)
                    walk(body, thread, visit, (*loops, (oid, i)))
            elif op.name == "scf.if":
                if thread.value(op.operands[0]):
                    walk(op.regions[0], thread, visit, loops)
            else:
                raise AssertionError(f"{what} inside {op.name}; teach the walk")

    return walk
