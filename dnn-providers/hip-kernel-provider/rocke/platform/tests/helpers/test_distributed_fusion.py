# SPDX-License-Identifier: MIT
"""Reference fallback, live peer delivery, typed CCO ABI and strict shape guards."""

import pytest
from rocke.core.ir import BF16, I32, I64, IRBuilder, PtrType
from rocke.core.verify import verify
from rocke.helpers.distributed import (
    Local,
    Machine,
    Reduction,
    Tile,
    compile_distributed,
)
from rocke.helpers.distributed_peer import example_spec, lower_peer_gather
from rocke.helpers.fusion_ir import FusionOp, FusionTensor, build_graph


def _tree_program(
    expr,
    ranks=None,
    *,
    size=2,
    strategy="auto",
    machine=None,
    reference_time=None,
    only_candidate=None
):
    graph = build_graph(
        tensors=[FusionTensor(n, (1,), "bf16") for n in ("X", "Y")],
        ops=[
            FusionOp(
                "sum", "all_reduce", ("X",), ("Y",), {"reduction_reference": "cert"}
            )
        ],
        inputs=("X",),
        outputs=("Y",),
    )
    sizes = {Tile("X", r, ()): size for r in range(4)}
    return compile_distributed(
        graph,
        sizes,
        {},
        machine or Machine((0, 0, 1, 1), net_start=10),
        bindings={"cert": Reduction({(): expr}, {(): 0}, fold_ranks=ranks)},
        reduction_strategy=strategy,
        reference_time=reference_time,
        only_candidate=only_candidate,
    )


def test_balanced_tree_placement_and_uncertified_arithmetic_sites():
    expr = ((1, 0), (3, 2))
    data = {Tile("X", r, ()): r for r in range(4)}
    for allowed, expected in ((None, {0}), (frozenset((3,)), {0, 3})):
        plan = _tree_program(expr, allowed, strategy="tree")
        assert {s.output.rank for s in plan.steps if s.action == "fold"} == expected
        assert plan.execute(data, {}, {"sum": lambda a, b: (a, b)}) == {
            Tile("Y", r, ()): expr for r in range(4)
        }
    picked = _tree_program(expr, frozenset(range(4)))
    assert (
        picked.reduction_strategy == "tree" and picked.strategy_times["chain"] is None
    )
    assert (
        min(s for s in picked.strategy_times.values() if s is not None)
        == picked.elapsed
    )
    control = _tree_program(expr, frozenset(range(4)), reference_time=0)
    assert control.choice == "reference" and control.reduction_strategy is None
    forced = _tree_program(
        expr, frozenset(range(4)), reference_time=0, only_candidate="all-tiles"
    )
    assert forced.choice == "all-tiles" and forced.strategy_times["chain"] is None
    blocked = _tree_program(
        expr, frozenset(range(4)), machine=Machine((0, 0, 1, 1), net_enabled=False)
    )
    assert blocked.choice == "reference"


def test_multiple_strategies_share_resolved_routes_and_local_reads():
    machine = Machine((9, 9, 4, 4))
    graph = build_graph(
        tensors=[FusionTensor(n, (1,), "bf16") for n in ("X", "A", "B", "Y")],
        ops=[
            FusionOp("route", "all_to_allv", ("X",), ("A",), {"route_table": "perm"}),
            FusionOp("local", "rocke_kernel", ("A",), ("B",), {"kernel": "pass"}),
            FusionOp(
                "sum", "all_reduce", ("B",), ("Y",), {"reduction_reference": "cert"}
            ),
        ],
        inputs=("X",),
        outputs=("Y",),
    )
    calls = []

    def footprint(op, tiles):
        calls.append(op.name)
        for t in tiles["A"]:
            yield t._replace(tensor="B"), iter((t,)), None

    data = {Tile("X", r, ()): r for r in range(4)}
    expr = ((0, 2), (3, 1))
    plan = compile_distributed(
        graph,
        dict.fromkeys(data, 2),
        {},
        machine,
        bindings={
            "perm": {t: iter(((t.rank, ()),)) for t in data},
            "pass": Local(footprint),
            "cert": Reduction({(): expr}, {(): 2}, fold_ranks=frozenset(range(4))),
        },
    )
    assert calls == ["local"]
    assert all(
        v == expr
        for v in plan.execute(
            data, {"local": lambda _, x: x}, {"sum": lambda a, b: (a, b)}
        ).values()
    )


def test_long_ordered_chain_and_contracted_arithmetic():
    from rocke.helpers.distributed_reduction import OrderedTree

    n = 1400
    expr = 0
    for r in range(1, n):
        expr = (r, expr)
    tree = OrderedTree.parse(expr)
    sites = tuple((r // 32) % 3 for r in range(n))
    assignment = tree.place(sites, {0, 1, 2}, n - 1, False)
    values = {i: r for i, r in enumerate(tree.vertices) if isinstance(r, int)}

    def combine(a, b):
        return (a + 3 * b) % 65537

    for i, _, operands, local in tree.workers(assignment):
        values[i] = OrderedTree.parse(local).evaluate(
            [values[j] for j in operands], combine
        )
    assert values[len(tree.vertices) - 1] == tree.evaluate(range(n), combine)


def test_ordered_worker_rounds_each_add_and_uses_wide_indices():
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
    from rocke.helpers.distributed_workers import BF16_ADD, lower_ordered_workers

    expr = ((0, 1), (2, 3))
    plan = _tree_program(expr, frozenset(range(4)), strategy="tree")
    kernels, binding = lower_ordered_workers(plan, {"sum": BF16_ADD})
    assert set(binding) == {i for i in plan.priority if plan.steps[i].action == "fold"}
    for kernel in kernels:
        ir = _lower_kernel_to_llvm_python(kernel, arch="gfx942", llvm_flavor="llvm22")
        assert (
            ir.count(" = fadd float ")
            == ir.count(" = fptrunc float ")
            == len(kernel.params) - 3
        )
        assert "ptr addrspace(1) %out, i64 %" in ir and "icmp ult i64" in ir
    assert lower_ordered_workers(plan, {"sum": "other rounding"}) is None
    odd = _tree_program(expr, size=3, strategy="tree")
    assert lower_ordered_workers(odd, {"sum": BF16_ADD}) is None


def test_footprint_infers_one_remote_peer_and_preserves_exposed_gather():
    ops = [
        FusionOp("g", "all_gather", ("X",), ("G",)),
        FusionOp("f", "use_next", ("G",), ("Y",)),
    ]
    tensors = [FusionTensor(k, (4,), "i32") for k in ("X", "G", "Y")]
    sizes = {Tile("X", r, ()): 4 for r in range(4)}

    def footprint(op, layout):
        for t in layout["G"]:
            if t.rank == (t.key[0] + 1) % 4:
                yield t._replace(tensor="Y"), (t,), 4

    for outs, deliveries in ((("Y",), 4), (("G", "Y"), 12)):
        g = build_graph(tensors=tensors, ops=ops, inputs=("X",), outputs=outs)
        plan = compile_distributed(g, sizes, {"f": Local(footprint)}, Machine((0,) * 4))
        assert sum(plan.steps[i].action == "move" for i in plan.priority) == deliveries
        values = plan.execute({t: t.rank for t in sizes}, {"f": lambda t, x: 2 * x}, {})
        assert all(values[Tile("Y", (r + 1) % 4, (r,))] == 2 * r for r in range(4))


@pytest.mark.parametrize(
    "kind,attrs",
    [
        ("all_gather", {"axis": 1}),
        ("all_reduce", {"reduction_reference": "trace"}),
    ],
)
def test_unknown_semantics_and_incomplete_descriptor_execute_reference(kind, attrs):
    op = FusionOp("x", kind, ("X",), ("Y",), attrs)
    g = build_graph(
        tensors=[FusionTensor(k, (2,), "i32") for k in ("X", "Y")],
        ops=[op],
        inputs=("X",),
        outputs=("Y",),
    )
    inp = {Tile("X", r, ()): 4 for r in range(2)}
    plan = compile_distributed(
        g,
        inp,
        {},
        Machine((0, 0)),
        bindings={"trace": Reduction({(): (0, 0)}, {(): 0})},
    )
    assert plan.choice == "reference" and plan.execute(inp, {}, {}, lambda x: x) is inp


def test_registered_window_operand_widths_and_result_address_space():
    from rocke.core.ir_serialize import parse, serialize

    b = IRBuilder("comm_signature")
    ctx = b.param("ctx", I64)
    w = b.param("window", I64)
    p = b.param("peer", I32)
    q = b.param("queue", I32)
    with pytest.raises(TypeError):
        b.comm_peer_ptr(w, w, w, BF16)
    with pytest.raises(ValueError):
        b.comm_peer_ptr(w, p, w, BF16, provider="unknown")
    peer_ptr = b.comm_peer_ptr(w, p, w, BF16)
    local_ptr = b.comm_local_ptr(w, w, BF16)
    assert peer_ptr.type == PtrType(BF16, "global")
    assert local_ptr.type == PtrType(BF16, "global")
    b.comm_put(ctx, p, w, w, w, w, w, q, remote_signal=True)
    b.comm_quiet(ctx, p, q)
    b.comm_wait_signal(ctx, p, q, w)
    b.ret()
    assert not verify(b.kernel)

    # Portable IR round-trip preserves all transport-agnostic comm.* ops
    rt = parse(serialize(b.kernel))
    assert not verify(rt)

    # Corrupted operand type or unknown provider must fail verification
    op = rt.body.ops[0]
    op.operands[1] = w
    assert any("comm.peer_ptr" in str(d) for d in verify(rt))
    op2 = rt.body.ops[2]
    op2.attrs["provider"] = "bogus"
    assert any("unknown comm provider" in str(d) for d in verify(rt))


def test_unknown_gemm_arithmetic_keeps_original():
    tensors = [
        FusionTensor(k, (128 if k == "Y" else 64, 64), "bf16")
        for k in ("A", "B", "C", "Y")
    ]
    ops = [
        FusionOp("f", "matmul", ("A", "B"), ("C",), {"alpha": 2}),
        FusionOp(
            "g", "all_gather", ("C",), ("Y",), {"axis": 0, "placement": "rank_rows"}
        ),
    ]
    g = build_graph(tensors=tensors, ops=ops, inputs=("A", "B"), outputs=("Y",))
    assert (
        lower_peer_gather(g, example_spec(), ranks=2, arch="gfx942", same_lsa_team=True)
        is None
    )


@pytest.mark.parametrize(
    "data_dependent,word_bytes", [(False, 4), (True, 4), (False, 8)]
)
def test_real_rocKE_consumer_footprint_and_fallback(data_dependent, word_bytes):
    from rocke.helpers.distributed_access import indexed_rows

    b = IRBuilder("read_one_rank", capture_loc=False)
    x = b.param("input", PtrType(I32, "global"))
    y = b.param("output", PtrType(I32, "global"))
    r = b.param("rank", I32)
    # A rank-major gather with one i32 per source, followed by a neighbor read.
    idx = b.mod(b.add(r, b.const_i32(1)), b.const_i32(4))
    if data_dependent:
        idx = b.global_load(x, idx, I32)
    v = b.global_load(x, idx, I32)
    b.global_store(y, b.thread_id_x(), v)
    b.ret()
    g = build_graph(
        tensors=[FusionTensor(k, (4,), "i32") for k in ("X", "G", "Y")],
        ops=[
            FusionOp("g", "all_gather", ("X",), ("G",)),
            FusionOp("read", "rocke_kernel", ("G",), ("Y",), {"kernel": "consumer"}),
        ],
        inputs=("X",),
        outputs=("Y",),
    )
    data = {Tile("X", i, ()): i for i in range(4)}
    plan = compile_distributed(
        g,
        dict.fromkeys(data, word_bytes),
        {},
        Machine((0,) * 4),
        bindings={
            "consumer": indexed_rows(b.kernel, ranks=4, lanes=1, words_per_tile=1)
        },
    )
    if data_dependent or word_bytes != 4:
        assert (
            plan.choice == "reference"
            and plan.execute(data, {}, {}, lambda x: 42) == 42
        )
    else:
        assert sum(plan.steps[i].action == "move" for i in plan.priority) == 4
        assert plan.execute(data, {"read": lambda t, x: x}, {}) == {
            Tile("Y", i, (0,)): (i + 1) % 4 for i in range(4)
        }
