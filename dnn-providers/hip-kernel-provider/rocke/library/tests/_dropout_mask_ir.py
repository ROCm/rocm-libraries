# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""IR helpers shared by the explicit-mask dropout host tests (dense and unified)."""

from __future__ import annotations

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
