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

__all__ = [
    "WAVE_LANES",
    "BlockValues",
    "IntegerThread",
    "base_pointer",
    "path_walk",
    "walk_ops",
]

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


class BlockValues:
    """What the threads of one workgroup share while they are walked one by one:
    the Values none of them computes from its thread id (kernel parameters, block
    ids, induction variables and the ops between them), each kept per value of the
    induction variables it reads. Pass one to every :class:`IntegerThread` of a
    workgroup, and only of that workgroup, to compute those values once for it."""

    def __init__(self):
        # (id(Value), induction variable values) -> value
        self.values = {}
        # id(Value) -> (reads a thread id, ids of the loops whose induction
        # variables it reads); a property of the IR, so of every thread.
        self.reads = {}


class IntegerThread:
    """The integer Values of one thread of one workgroup: kernel parameters, block
    and thread ids, the induction variables of the loops being walked, and the
    integer ops between them. Anything else on an address path fails the test with
    its op name, so the walk never guesses.

    With ``shared``, the :class:`BlockValues` of the thread's workgroup, a value is
    kept with the induction variable values it was computed at, so a loop's next
    iteration recomputes only what reads its induction variable, and the values
    that read no thread id are computed once for the workgroup. Without it, every
    value is recomputed after an induction variable changes."""

    def __init__(self, params, block, tid, shared=None):
        self._params, self._block, self._tid = params, block, tid
        self._ivs = {}
        self._memo = {}
        self._shared = shared

    def set_iv(self, loop, value):
        self._ivs[id(loop)] = value
        if self._shared is None:
            self._memo.clear()

    def value(self, v, tid=None):
        tid = self._tid if tid is None else tid
        if self._shared is None:
            memo, key = self._memo, (id(v), tid)
        else:
            reads_tid, loops = self._reads(v)
            ivs = tuple(self._ivs[loop] for loop in loops)
            if reads_tid:
                memo, key = self._memo, (id(v), tid, ivs)
            else:
                memo, key = self._shared.values, (id(v), ivs)
        if key not in memo:
            memo[key] = self._compute(v, tid)
        return memo[key]

    def _reads(self, v):
        """Whether ``v`` reads a thread id, and the ids of the loops whose induction
        variables it reads, in a fixed order: the inputs :meth:`_compute` takes."""
        reads = self._shared.reads.get(id(v))
        if reads is None:
            op = v.op
            if op is None or op.name in ("arith.constant", "gpu.block_id"):
                reads = (False, ())
            elif op.name in ("gpu.thread_id", "tile.lane_id"):
                reads = (True, ())
            elif op.name == "scf.for":
                reads = (False, (id(op),))
            else:
                tid, loops = op.name == "tile.readfirstlane", {}
                for operand in op.operands:
                    operand_tid, operand_loops = self._reads(operand)
                    tid = tid or operand_tid
                    loops.update(dict.fromkeys(operand_loops))
                reads = (tid, tuple(loops))
            self._shared.reads[id(v)] = reads
        return reads

    def _compute(self, v, tid):
        op = v.op
        if op is None:
            assert v.name in self._params, f"address reads parameter {v.name}"
            return self._params[v.name]
        name = op.name
        operands = op.operands
        if name == "scf.for":
            assert v.name == op.attrs["iv"], f"address reads loop-carried {v.name}"
            return self._ivs[id(op)]
        if name == "arith.constant":
            return op.attrs["value"]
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
        if name == "arith.zext":
            return self.value(operands[0], tid) & _U32
        if name == "arith.cmp":
            a, b = (self.value(o, tid) for o in operands)
            return _PREDICATES[op.attrs["pred"]](a, b)
        if name == "arith.select":
            cond, a, b = (self.value(o, tid) for o in operands)
            return a if cond else b
        assert name in _INT_OPS, f"address computes {name} ({v.name})"
        a, b = (self.value(o, tid) for o in operands)
        return _INT_OPS[name](a, b)


def path_walk(wanted, what):
    """``walk(region, thread, visit)``: one thread's run of ``region`` along the ops
    ``wanted`` accepts. Each ``scf.for`` that holds one runs its real trip count, an
    ``scf.if`` (a then region only; rocKE spells an if/else ``scf.if_else``) runs
    when its condition holds, and ``visit(op, thread, loops)`` sees each accepted op,
    ``loops`` naming the iterations around it. Any other op that holds one fails,
    naming ``what``, so the walk never skips one."""
    on_path = {}

    def ops_to_walk(region):
        """The ops of ``region`` that ``wanted`` accepts or that hold one."""
        if id(region) not in on_path:
            on_path[id(region)] = [
                op
                for op in region.ops
                if wanted(op) or any(ops_to_walk(r) for r in op.regions)
            ]
        return on_path[id(region)]

    def walk(region, thread, visit, loops=()):
        for op in ops_to_walk(region):
            if wanted(op):
                visit(op, thread, loops)
            elif op.name == "scf.for":
                lo, hi, step = (thread.value(o) for o in op.operands[:3])
                for i in range(lo, hi, step):
                    thread.set_iv(op, i)
                    walk(op.regions[0], thread, visit, (*loops, (id(op), i)))
            elif op.name == "scf.if":
                if thread.value(op.operands[0]):
                    walk(op.regions[0], thread, visit, loops)
            else:
                raise AssertionError(f"{what} inside {op.name}; teach the walk")

    return walk
