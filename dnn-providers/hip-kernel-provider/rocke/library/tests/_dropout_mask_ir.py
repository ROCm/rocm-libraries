# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""IR helpers shared by the explicit-mask dropout host tests (dense and unified)."""

from __future__ import annotations

from types import SimpleNamespace

from ._bounds_check_ir import walk_ops


def int_ops(ops):
    """The scalar integer ops of ``ops`` the integer evaluator runs."""
    return [
        op
        for op in ops
        if not op.regions
        and op.results
        and op.results[0].type.name in ("i1", "i32", "i64")
    ]


def assert_i64_byte_offsets(test, kernel, param):
    """Every ``tile.global_ptr_add`` off the ``param`` pointer takes an offset
    computed in i64 throughout: the chain back to its zext, param and
    constant leaves holds no narrower integer, so planes past 2 GiB do not wrap.
    Returns how many offsets were checked."""
    defs = {}
    for op in walk_ops(kernel.body):
        for result in op.results:
            defs[result.name] = op

    def check(value, where):
        test.assertEqual(value.type.name, "i64", f"{where}: {value.name}")
        op = defs.get(value.name)
        if op is None or op.name == "arith.constant":
            return
        if op.name == "arith.zext":
            # Indices may come from i32 arithmetic; a product formed in i32 and
            # widened after would already have wrapped.
            narrow = defs.get(op.operands[0].name)
            test.assertNotIn(
                getattr(narrow, "name", None), ("arith.mul", "arith.shl"), where
            )
            return
        test.assertIn(op.name, ("arith.add", "arith.mul", "arith.shl"), where)
        for operand in op.operands:
            check(operand, where)

    adds = [
        op
        for op in walk_ops(kernel.body)
        if op.name == "tile.global_ptr_add" and op.operands[0].name == f"%{param}"
    ]
    for op in adds:
        check(op.operands[1], f"{kernel.name} {param} offset")
    return len(adds)


def mask_branches(kernel):
    """The mask-load branches of a kernel: if/else ops whose loads read a row
    pointer derived from the ``dropout_mask`` param."""
    ops = list(walk_ops(kernel.body))
    rows = {
        op.results[0].name
        for op in ops
        if op.name == "tile.global_ptr_add"
        and op.operands[0].name.lstrip("%") == "dropout_mask"
    }
    loads = ("memref.global_load_vN", "memref.global_load_typed")
    return [
        op
        for op in ops
        if op.name == "scf.if_else"
        and any(
            inner.name in loads and inner.operands[0].name in rows
            for inner in op.regions[0].ops
        )
    ]


def assert_mask_scale_ir(test, ir):
    """The scale comes from memory only behind a null check, and reaches the
    epilogue through that branch."""
    test.assertRegex(ir, r"ptrtoint ptr addrspace\(1\) %dropout_scale_ptr to i64")
    test.assertRegex(ir, r"phi float \[[^\n]*%dropout_scale\b")


def assert_dropout_ir(test, kernel, ir, flag, *, branch_results=None):
    """The IR of a kernel with ``flag`` on ("dropout" or "dropout_mask") uses
    every param its form declares, so a body that lost one fails here. The
    caller adds what is its own (null checks, extents, the load width)."""
    if flag == "dropout":
        test.assertRegex(ir, r"icmp sgt i32 [^\n]*%dropout_threshold")
        test.assertRegex(ir, r"fmul [^\n]*%dropout_scale")
        return
    # Every mask value of every tile multiplies P: a body that dropped the
    # product would leave a branch's results unread.
    branches = mask_branches(kernel)
    test.assertGreater(len(branches), 0)
    fmul_operands = {
        v.name
        for op in walk_ops(kernel.body)
        if op.name == "arith.fmul"
        for v in op.operands
    }
    for branch in branches:
        if branch_results is not None:
            test.assertEqual(len(branch.results), branch_results)
        unread = [r.name for r in branch.results if r.name not in fmul_operands]
        test.assertEqual(unread, [])
    assert_mask_scale_ir(test, ir)


def capture_launches():
    """Stand-ins for ``compile_kernel`` and ``KernelLauncher`` that record the
    kernels built and, per launch, the signature's names and the values bound.
    Returns ``(built, bound, compile_kernel, launcher)``."""
    built, bound = [], []

    def compile_kernel(kernel, *, arch, **_):
        built.append(kernel)
        return SimpleNamespace(hsaco=b"", kernel_name=kernel.name)

    def launcher(*, signature, **_):
        names = [a["name"] for a in signature]
        return lambda vals, **__: bound.append((names, dict(vals)))

    return built, bound, compile_kernel, launcher
