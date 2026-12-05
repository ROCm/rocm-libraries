# SPDX-License-Identifier: MIT
"""Lower placed scalar BF16 reduction workers with the existing rocKE typed IR."""

from hashlib import sha256

from ..core.ir import BF16, I64, IRBuilder, PtrType
from .distributed_reduction import OrderedTree

BF16_ADD = "bf16-f32-add-bf16-rne"
BLOCK_SIZE = 256


def lower_ordered_workers(plan, primitives):
    """Return unique kernels and fold-step bindings. An unbound arithmetic signature needs its reference.

    Each boundary operand is a contiguous, ready buffer with the same number of BF16 elements.
    The caller passes those pointers in step.args order, an output pointer, then a u64 count.
    """
    if plan.choice == "reference":
        return None
    kernels, bindings = {}, {}
    for i in plan.priority:
        step = plan.steps[i]
        if step.action != "fold":
            continue
        if primitives.get(step.op) != BF16_ADD or step.size % 2:
            return None
        tree = OrderedTree.parse(step.expression)
        n = len(step.args)
        if sorted(v for v in tree.vertices if isinstance(v, int)) != list(range(n)):
            return None
        key = tuple(tree.vertices)
        if key not in kernels:
            digest = sha256(repr((BF16_ADD, key)).encode("ascii")).hexdigest()
            b = IRBuilder("dist_ordered_sum_" + digest, capture_loc=False)
            source = [b.param(f"x{j}", PtrType(BF16, "global")) for j in range(n)]
            out = b.param("out", PtrType(BF16, "global"))
            count = b.param("count", I64)
            base = b.mul(b.zext(b.block_id_x(), I64), b.const_i64(BLOCK_SIZE))
            idx = b.add(base, b.zext(b.thread_id_x(), I64))
            with b.scf_if(b.cmp_ult(idx, count)):
                values = [b.global_load_bf16(ptr, idx) for ptr in source]

                def add(left, right, _b=b):
                    return _b.trunc_f32_to_bf16(
                        _b.fadd(_b.cast_to_f32(left), _b.cast_to_f32(right))
                    )

                b.global_store(out, idx, tree.evaluate(values, add), align=2)
            b.ret()
            kernels[key] = b.kernel
        bindings[i] = kernels[key].name
    return list(kernels.values()), bindings
