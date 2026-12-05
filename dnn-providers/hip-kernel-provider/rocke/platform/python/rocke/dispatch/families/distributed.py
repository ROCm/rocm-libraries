# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Graph-level distributed portfolio compiler and AllReduce -> ReduceScatter rewrite.

Binds distributed ``FusionGraph`` compositions through ``compile_distributed``,
applies semantic-preserving graph rewrites, selects target-appropriate rocKE
specs, calibrates qualified backends with cache reuse, and falls back cleanly
to a native collective backend whenever a contract, topology, or provider
requirement is not met.

Supported compositions:
  1. ``GEMM -> AllReduce`` (registered and ordinary output placements)
  2. ``GEMM -> ReduceScatter [-> Sharded Row-Wise Consumer(s)]``
  3. ``AllGather -> GEMM`` (input-panel gather + GEMM)
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from dataclasses import fields as dc_fields
from dataclasses import replace as dc_replace

from ...helpers.distributed import (
    Exchange,
    Local,
    Machine,
    Reduction,
    Tile,
    compile_distributed,
)
from ...helpers.fuse import (
    GELU,
    BiasAdd,
    Clamp,
    EpilogueOp,
    ReLU,
    ResidualAdd,
    ResidualMul,
    Scale,
    SiLU,
)
from ...helpers.fusion_ir import FusionGraph, FusionOp, FusionTensor, build_graph
from ...instances.common.distributed_sdma import (
    SUPPORTED_DISTRIBUTED_DTYPES,
    SUPPORTED_SDMA_ARCHES,
    AllGatherGemmSpec,
    FoldEpilogueSpec,
    GemmAllReduceSpec,
    build_allgather_gemm,
    build_gemm_allreduce,
    select_allgather_gemm_spec,
    select_gemm_allreduce_spec,
)
from ..core import (
    CandidateRegistry,
    Capability,
    DispatchResult,
    KernelCandidate,
    KernelId,
    OperatorRequest,
    Ranker,
    selector_matches,
    stable_json_hash,
)

# GEMM -> AllReduce backends
NATIVE_ORDINARY = "rccl-full"
NATIVE_REGISTERED = "rccl-full-registered"
BULK_REGISTERED = "sdma-inplace-mori-gather"
BULK_ORDINARY = "sdma-deliver-ordinary"
FUSED_REGISTERED = "gemm-post-on-ready"
FUSED_ORDINARY = "gemm-post-on-ready-ordinary"

# GEMM -> ReduceScatter [-> Update] backends
NATIVE_RS = "rccl-rs-update"
BULK_RS = "sdma-bulk-rs-update"
FUSED_RS = "gemm-post-on-ready-rs-update"

# AllGather -> GEMM backends
NATIVE_AG_GEMM = "rccl-ag-gemm"
SDMA_SEQ_AG_GEMM = "sdma-seq-ag-gemm"
SDMA_OV_AG_GEMM = "sdma-ov-ag-gemm"

# Sequence-Parallel GEMM -> ReduceScatter -> Fold+Res+RMSNorm backends
NATIVE_TP_NORM = "rccl-tp-rmsnorm"
FUSED_SP_NORM = "rocke-sp-rs-fold-rmsnorm"

# General GEMM -> ReduceScatter -> Sharded Row-Wise Consumer Chain backends
NATIVE_TP_SHARDED = "rccl-tp-sharded"
FUSED_RS_SHARDED = "rocke-rs-fold-sharded"

ROWWISE_KERNELS = frozenset(
    {
        "residual_rmsnorm",
        "rmsnorm",
        "layernorm",
        "residual_add",
        "residual_mul",
        "bias_add",
        "dropout",
        "gelu",
        "silu",
        "relu",
        "swiglu",
        "geglu",
        "scale",
        "cast",
        "sharded_update",
    }
)

PLACEMENTS = ("registered", "ordinary")

_INPUT_DTYPE_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp64": 8,
    "fp8": 1,
    "fp8e4m3": 1,
    "int8": 1,
}
_OUTPUT_DTYPE_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp64": 8,
    "fp8": 4,
    "int8": 4,
    "i32": 4,
}


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _normalize_gemm_dtype(a_dtype: str, c_dtype: str) -> str | None:
    if a_dtype == "fp8e4m3":
        a_dtype = "fp8"
    if a_dtype in ("bf16", "fp16", "fp32", "fp64") and c_dtype == a_dtype:
        return a_dtype
    if a_dtype == "fp8" and c_dtype == "fp32":
        return "fp8"
    if a_dtype == "int8" and c_dtype in ("int32", "i32"):
        return "int8"
    return None


def gemm_allreduce_graph(
    shape: tuple[int, int, int], *, dtype: str = "bf16"
) -> FusionGraph:
    """Construct the standard rocKE FusionGraph for distributed GEMM -> AllReduce."""
    m, n, k = shape
    in_dt = "fp8e4m3" if dtype == "fp8" else dtype
    out_dt = "fp32" if dtype == "fp8" else ("i32" if dtype == "int8" else dtype)
    return build_graph(
        tensors=[
            FusionTensor("A", (m, k), in_dt),
            FusionTensor("B", (n, k), in_dt),
            FusionTensor("C", (m, n), out_dt),
            FusionTensor("Y", (m, n), out_dt),
        ],
        ops=[
            FusionOp(
                "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": f"{dtype}_gemm"}
            ),
            FusionOp(
                "sum", "all_reduce", ("C",), ("Y",), {"reduction_reference": "trace"}
            ),
        ],
        inputs=("A", "B"),
        outputs=("Y",),
    )


def gemm_reducescatter_graph(
    shape: tuple[int, int, int],
    *,
    ranks: int = 8,
    with_update: bool = True,
    dtype: str = "bf16",
) -> FusionGraph:
    """Construct the standard rocKE FusionGraph for DP/FSDP GEMM -> ReduceScatter [-> Update]."""
    m, n, k = shape
    in_dt = "fp8e4m3" if dtype == "fp8" else dtype
    out_dt = "fp32" if dtype == "fp8" else ("i32" if dtype == "int8" else dtype)
    tensors = [
        FusionTensor("A", (m, k), in_dt),
        FusionTensor("B", (n, k), in_dt),
        FusionTensor("C", (m, n), out_dt),
        FusionTensor("S", (m // ranks, n), out_dt),
    ]
    ops = [
        FusionOp(
            "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": f"{dtype}_gemm"}
        ),
        FusionOp(
            "rs", "reduce_scatter", ("C",), ("S",), {"reduction_reference": "trace"}
        ),
    ]
    inputs: tuple[str, ...] = ("A", "B")
    outputs: tuple[str, ...] = ("S",)
    if with_update:
        tensors.extend(
            [
                FusionTensor("W", (m // ranks, n), out_dt),
                FusionTensor("W_out", (m // ranks, n), out_dt),
            ]
        )
        ops.append(
            FusionOp(
                "update",
                "rocke_kernel",
                ("W", "S"),
                ("W_out",),
                {"kernel": "sharded_update"},
            )
        )
        inputs = ("A", "B", "W")
        outputs = ("W_out",)
    return build_graph(tensors=tensors, ops=ops, inputs=inputs, outputs=outputs)


def allgather_gemm_graph(
    m_panel: int,
    n: int,
    k: int,
    *,
    ranks: int = 8,
    dtype: str = "bf16",
) -> FusionGraph:
    """Construct the standard rocKE FusionGraph for TP/SP AllGather -> GEMM."""
    return build_graph(
        tensors=[
            FusionTensor("A_local", (m_panel, k), dtype),
            FusionTensor("A_full", (ranks * m_panel, k), dtype),
            FusionTensor("B", (n, k), dtype),
            FusionTensor("Y", (ranks * m_panel, n), dtype),
        ],
        ops=[
            FusionOp("gather", "all_gather", ("A_local",), ("A_full",), {}),
            FusionOp(
                "gemm",
                "rocke_kernel",
                ("A_full", "B"),
                ("Y",),
                {"kernel": f"{dtype}_panel_gemm"},
            ),
        ],
        inputs=("A_local", "B"),
        outputs=("Y",),
    )


def gemm_allreduce_rmsnorm_graph(
    shape: tuple[int, int, int],
    *,
    public_ar: bool = False,
    dtype: str = "bf16",
) -> FusionGraph:
    """Construct a Tensor-Parallel GEMM -> AllReduce -> Residual+RMSNorm graph.

    When ``public_ar=False`` (only the normalized output ``Z`` is demanded
    downstream), :func:`rewrite_allreduce_to_reducescatter` lowers ``AllReduce``
    to ``ReduceScatter`` and shards the row-wise ``Residual+RMSNorm`` consumer.
    """
    m, n, k = shape
    outputs = ("Y", "Z") if public_ar else ("Z",)
    return build_graph(
        tensors=[
            FusionTensor("A", (m, k), dtype),
            FusionTensor("B", (n, k), dtype),
            FusionTensor("C", (m, n), dtype),
            FusionTensor("Y", (m, n), dtype),
            FusionTensor("R", (m, n), dtype),
            FusionTensor("G", (n,), dtype),
            FusionTensor("Z", (m, n), dtype),
        ],
        ops=[
            FusionOp(
                "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": f"{dtype}_gemm"}
            ),
            FusionOp(
                "sum", "all_reduce", ("C",), ("Y",), {"reduction_reference": "trace"}
            ),
            FusionOp(
                "norm",
                "rocke_kernel",
                ("Y", "R", "G"),
                ("Z",),
                {"kernel": "residual_rmsnorm"},
            ),
        ],
        inputs=("A", "B", "R", "G"),
        outputs=outputs,
    )


_GEMM_KERNELS = frozenset(
    {
        "gemm",
        "panel_gemm",
        *(f"{d}_gemm" for d in SUPPORTED_DISTRIBUTED_DTYPES),
        *(f"{d}_panel_gemm" for d in SUPPORTED_DISTRIBUTED_DTYPES),
    }
)


def _is_row_major_contiguous(t: FusionTensor) -> bool:
    if t.layout != "contiguous":
        return False
    if not t.strides:
        return True
    if len(t.strides) != len(t.shape):
        return False
    expected: list[int] = []
    stride = 1
    for dim in reversed(t.shape):
        expected.append(stride)
        stride *= int(dim)
    expected.reverse()
    return tuple(t.strides) == tuple(expected)


def _is_gemm_op(op: FusionOp) -> bool:
    return (
        op.kind == "rocke_kernel"
        and not op.side_effects
        and len(op.inputs) == 2
        and len(op.outputs) == 1
        and op.attrs.get("kernel") in _GEMM_KERNELS
    )


def _is_rowwise_op(op: FusionOp) -> bool:
    if op.side_effects:
        return False
    if op.kind == "pointwise_same_layout":
        return True
    if op.kind != "rocke_kernel":
        return False
    if op.attrs.get("sharding_invariant") is True:
        return True
    return op.attrs.get("kernel") in ROWWISE_KERNELS


def _try_shard_single_allreduce(
    graph: FusionGraph,
    ar_op: FusionOp,
    *,
    ranks: int,
    allow_sharded_output: bool = False,
    contracts: dict | None = None,
) -> tuple[FusionGraph | None, str]:
    """Attempt to rewrite one private ``all_reduce`` op into ``reduce_scatter`` + sharded consumers."""
    contracts = contracts or {}
    if ar_op.name in contracts:
        ar_c = contracts[ar_op.name]
        if not isinstance(ar_c, Reduction) or not ar_c.replicate:
            return None, f"custom contract on {ar_op.name} prevents sharding"
    if ar_op.side_effects or len(ar_op.inputs) != 1 or len(ar_op.outputs) != 1:
        return None, "all_reduce op has side effects or non-unary signature"

    ar_out = ar_op.outputs[0]
    if ar_out in graph.outputs:
        return (
            None,
            f"AllReduce output {ar_out!r} is publicly demanded in graph.outputs",
        )

    ar_tensor = graph.tensors[ar_out]
    if len(ar_tensor.shape) != 2:
        return None, f"AllReduce output {ar_out!r} is not 2-D: shape={ar_tensor.shape}"
    m, n = ar_tensor.shape
    if m % ranks != 0:
        return None, f"M={m} is not divisible by ranks={ranks}"

    ops = list(graph.topological_ops())
    tainted = {ar_out}
    downstream_ops: list[FusionOp] = []
    for op in ops:
        if op is ar_op:
            continue
        if any(inp in tainted for inp in op.inputs):
            if op.name in contracts:
                return (
                    None,
                    f"custom contract on downstream op {op.name!r} prevents sharding",
                )
            if not _is_rowwise_op(op):
                return (
                    None,
                    (
                        f"consumer {op.name!r} (kind={op.kind!r}, kernel={op.attrs.get('kernel')!r}) "
                        f"is not row-wise sharding-invariant"
                    ),
                )
            for inp in op.inputs:
                if inp in tainted:
                    continue
                shp = graph.tensors[inp].shape
                if shp == (m, n) or shp == (m // ranks, n) or shp == (n,):
                    continue
                return (
                    None,
                    f"auxiliary input {inp!r} shape={shp} incompatible with row-sharded ({m // ranks}, {n})",
                )
            downstream_ops.append(op)
            tainted.update(op.outputs)

    if not downstream_ops:
        return None, "AllReduce has no downstream row-wise consumer"

    sharded_public_outputs = [out for out in graph.outputs if out in tainted]
    if sharded_public_outputs and not allow_sharded_output:
        return (
            None,
            f"sharding public output(s) {sharded_public_outputs} requires allow_sharded_output=True",
        )

    downstream_ids = {id(op) for op in downstream_ops}
    non_downstream_reads = {
        inp for op in ops if id(op) not in downstream_ids for inp in op.inputs
    }
    sharded_tensors = set(tainted)
    for op in downstream_ops:
        for inp in op.inputs:
            if inp in tainted:
                continue
            if graph.tensors[inp].shape == (m, n):
                if inp in non_downstream_reads or inp in graph.outputs:
                    return (
                        None,
                        f"auxiliary input {inp!r} is shared with a non-sharded consumer or graph output",
                    )
                sharded_tensors.add(inp)

    for name in sharded_tensors:
        t_sh = graph.tensors[name]
        if t_sh.shape == (m, n) and not _is_row_major_contiguous(t_sh):
            return (
                None,
                (
                    f"tensor {name!r} has non-contiguous layout ({t_sh.layout!r}, strides={t_sh.strides}) "
                    "and cannot be row-sharded in place"
                ),
            )

    new_tensors = [
        (
            FusionTensor(
                name,
                (m // ranks, n),
                t.dtype,
                layout=t.layout,
                strides=t.strides,
            )
            if name in sharded_tensors and t.shape == (m, n)
            else FusionTensor(
                name,
                tuple(t.shape),
                t.dtype,
                layout=t.layout,
                strides=t.strides,
            )
        )
        for name, t in graph.tensors.items()
    ]
    new_ops = [
        FusionOp(
            op.name,
            "reduce_scatter" if op is ar_op else op.kind,
            op.inputs,
            op.outputs,
            dict(op.attrs),
            side_effects=op.side_effects,
        )
        for op in ops
    ]
    rewritten = build_graph(
        tensors=new_tensors,
        ops=new_ops,
        inputs=tuple(graph.inputs),
        outputs=tuple(graph.outputs),
    )
    return (
        rewritten,
        (
            f"rewrote private AllReduce({ar_out}) -> {[op.name for op in downstream_ops]} "
            f"into ReduceScatter -> sharded consumer (eliminated AllGather)"
        ),
    )


def _is_canonical_allgather_contract(
    rs_op: FusionOp,
    ag_op: FusionOp,
    mid_name: str,
    *,
    ranks: int | None,
    contracts: dict | None,
    bindings: dict | None,
) -> bool:
    """Return True iff ``rs_op -> ag_op`` is provably equivalent to replicated AllReduce."""
    if ag_op.attrs:
        return False
    rs_allowed = set() if not rs_op.attrs else {"reduction_reference"}
    if not (set(rs_op.attrs) <= rs_allowed):
        return False
    contracts = contracts or {}
    bindings = bindings or {}
    if rs_op.name in contracts:
        rs_rule = contracts[rs_op.name]
    elif "reduction_reference" in rs_op.attrs:
        rs_rule = bindings.get(rs_op.attrs["reduction_reference"])
    else:
        rs_rule = None
    if rs_rule is not None and (
        not isinstance(rs_rule, Reduction) or rs_rule.replicate
    ):
        return False
    # Default Exchange(routes=None) and absent gather contracts prefix keys with
    # the source rank, whereas replicated all_reduce preserves reduction keys.
    # Collapse RS -> AG only when an explicit key-preserving Exchange proves
    # identical output tile keys and ordering.
    if ag_op.name not in contracts:
        return False
    ag_contract = contracts[ag_op.name]
    if not isinstance(ag_contract, Exchange) or ag_contract.routes is None:
        return False
    if ranks is None or ranks < 1 or not isinstance(rs_rule, Reduction):
        return False
    expected = {
        Tile(mid_name, owner, key): {(dst, key) for dst in range(ranks)}
        for key, owner in rs_rule.owners.items()
    }
    if not isinstance(ag_contract.routes, dict) or set(ag_contract.routes) != set(
        expected
    ):
        return False
    for src_tile, dst_pairs in ag_contract.routes.items():
        dst_list = list(dst_pairs)
        if len(dst_list) != ranks or set(dst_list) != expected[src_tile]:
            return False
    return True


def _collapse_reducescatter_allgather(
    graph: FusionGraph,
    *,
    ranks: int | None = None,
    contracts: dict | None = None,
    bindings: dict | None = None,
) -> tuple[FusionGraph, list[str]]:
    """Collapse any adjacent private ``reduce_scatter -> all_gather`` into ``all_reduce``."""
    ops = list(graph.topological_ops())
    notes: list[str] = []
    skip_ids: set[int] = set()
    new_ops: list[FusionOp] = []
    removed_tensors: set[str] = set()

    for idx, op in enumerate(ops):
        if id(op) in skip_ids:
            continue
        if (
            op.kind == "reduce_scatter"
            and not op.side_effects
            and len(op.inputs) == 1
            and len(op.outputs) == 1
            and op.outputs[0] not in graph.outputs
        ):
            mid = op.outputs[0]
            users = [u for u in ops[idx + 1 :] if mid in u.inputs]
            if (
                len(users) == 1
                and users[0].kind == "all_gather"
                and not users[0].side_effects
                and users[0].inputs == (mid,)
                and len(users[0].outputs) == 1
            ):
                ag = users[0]
                mid_t = graph.tensors[mid]
                out_t = graph.tensors[ag.outputs[0]]
                shape_ok = (
                    mid_t.dtype == out_t.dtype
                    and _is_row_major_contiguous(mid_t)
                    and _is_row_major_contiguous(out_t)
                    and len(mid_t.shape) == 2
                    and len(out_t.shape) == 2
                    and mid_t.shape[1] == out_t.shape[1]
                    and (ranks is None or out_t.shape[0] == mid_t.shape[0] * ranks)
                )
                if shape_ok and _is_canonical_allgather_contract(
                    op,
                    ag,
                    mid,
                    ranks=ranks,
                    contracts=contracts,
                    bindings=bindings,
                ):
                    skip_ids.add(id(ag))
                    removed_tensors.add(mid)
                    new_ops.append(
                        FusionOp(
                            op.name,
                            "all_reduce",
                            op.inputs,
                            ag.outputs,
                            dict(op.attrs),
                            side_effects=False,
                        )
                    )
                    notes.append(
                        f"collapsed {op.name}->{ag.name} into all_reduce({ag.outputs[0]})"
                    )
                    continue
        new_ops.append(
            FusionOp(
                op.name,
                op.kind,
                op.inputs,
                op.outputs,
                dict(op.attrs),
                side_effects=op.side_effects,
            )
        )

    if not notes:
        return graph, notes
    new_tensors = [
        FusionTensor(name, tuple(t.shape), t.dtype, layout=t.layout, strides=t.strides)
        for name, t in graph.tensors.items()
        if name not in removed_tensors
    ]
    return (
        build_graph(
            tensors=new_tensors,
            ops=new_ops,
            inputs=tuple(graph.inputs),
            outputs=tuple(graph.outputs),
        ),
        notes,
    )


def optimize_distributed_graph(
    graph: FusionGraph,
    *,
    ranks: int,
    allow_sharded_output: bool = False,
    contracts: dict | None = None,
    bindings: dict | None = None,
) -> tuple[FusionGraph, dict]:
    """Run general distributed collective rewrites over a ``FusionGraph``.

    Applies soundness-preserving passes across **all** eligible collectives in
    the graph (not limited to a single collective or a single consumer kind):

      1. Collapses private ``reduce_scatter -> all_gather`` pairs into ``all_reduce``
         when shapes and exchange routes match a replicated AllReduce.
      2. Rewrites every private ``all_reduce -> rowwise consumer DAG`` into
         ``reduce_scatter -> sharded consumer DAG`` when ``allow_sharded_output``
         is enabled and no auxiliary input aliases outside the sharded region.
    """
    current, collapsed = _collapse_reducescatter_allgather(
        graph, ranks=ranks, contracts=contracts, bindings=bindings
    )
    rewrites: list[str] = list(collapsed)
    sharded_rewrites = 0
    reasons: list[str] = []

    if not allow_sharded_output:
        reasons.append("replicated output demanded; keeping AllReduce")
    elif ranks < 2:
        reasons.append(f"ranks={ranks} < 2")
    else:
        ar_names = [
            op.name for op in current.topological_ops() if op.kind == "all_reduce"
        ]
        if not ar_names:
            reasons.append("no all_reduce op to rewrite")
        for ar_name in ar_names:
            ar_op = current.ops.get(ar_name)
            if ar_op is None or ar_op.kind != "all_reduce":
                continue
            updated, msg = _try_shard_single_allreduce(
                current,
                ar_op,
                ranks=ranks,
                allow_sharded_output=allow_sharded_output,
                contracts=contracts,
            )
            if updated is not None:
                current = updated
                rewrites.append(msg)
                sharded_rewrites += 1
            else:
                reasons.append(msg)

    did_rewrite = len(rewrites) > 0
    did_shard = sharded_rewrites > 0
    return current, {
        "rewritten": did_rewrite,
        "rewrites": rewrites,
        "reason": (
            "; ".join(rewrites)
            if did_rewrite
            else ("; ".join(reasons) or "no rewrite applied")
        ),
        "traffic_reduction": 2.0 if did_shard else 1.0,
        "compute_reduction": float(ranks) if did_shard else 1.0,
    }


def rewrite_allreduce_to_reducescatter(
    graph: FusionGraph,
    *,
    ranks: int,
    sharded_output: bool = False,
) -> tuple[FusionGraph, dict]:
    """Compatibility wrapper over :func:`optimize_distributed_graph`."""
    return optimize_distributed_graph(
        graph, ranks=ranks, allow_sharded_output=sharded_output
    )


def extract_fold_epilogue(
    graph: FusionGraph,
    rs_out: str,
    trailing_ops: list[FusionOp],
    *,
    row_width: int,
    dtype: str,
) -> FoldEpilogueSpec | None:
    """Automatically extract a register-fusable :class:`FoldEpilogueSpec` from trailing ops.

    Maps any linear chain of side-effect-free pointwise ops (using rocKE's
    :mod:`rocke.helpers.fuse` ``EpilogueOp`` algebra) plus an optional trailing
    row normalization (``rmsnorm`` / ``layernorm``) into a single
    :class:`FoldEpilogueSpec` fused directly into ``OrderedFold``. Returns
    ``None`` cleanly if any op cannot be register-fused (so the caller falls
    back to unfused sharded execution while keeping the ReduceScatter win).
    """
    if not trailing_ops:
        return None
    if dtype not in ("bf16", "fp16", "fp32"):
        return None

    all_ops = list(graph.topological_ops())
    ep_ops: list[EpilogueOp] = []
    cur = rs_out
    final_norm: tuple[str, float] | None = None

    for idx, op in enumerate(trailing_ops):
        is_last = idx == len(trailing_ops) - 1
        if op.side_effects or cur not in op.inputs or len(op.outputs) != 1:
            return None
        out_name = op.outputs[0]
        if not is_last:
            if out_name in graph.outputs:
                return None
            # Intermediate must only feed the next op in this fused chain
            if any(
                out_name in u.inputs for u in all_ops if u is not trailing_ops[idx + 1]
            ):
                return None

        tag = (
            op.attrs.get("kernel") if op.kind == "rocke_kernel" else op.attrs.get("op")
        )
        aux_inputs = [inp for inp in op.inputs if inp != cur]
        if any(not _is_row_major_contiguous(graph.tensors[inp]) for inp in aux_inputs):
            return None

        cur_shape = graph.tensors[cur].shape
        out_t = graph.tensors[out_name]
        if (
            not _is_row_major_contiguous(out_t)
            or out_t.shape != cur_shape
            or out_t.dtype != dtype
        ):
            return None
        if tag == "bias_add" and len(aux_inputs) == 1:
            aux_t = graph.tensors[aux_inputs[0]]
            if aux_t.shape != (row_width,) or aux_t.dtype != dtype:
                return None
            ep_ops.append(BiasAdd(param_name=aux_inputs[0], dtype=dtype))
        elif tag == "residual_add" and len(aux_inputs) == 1:
            aux_t = graph.tensors[aux_inputs[0]]
            if (
                len(aux_t.shape) != 2
                or aux_t.shape != cur_shape
                or aux_t.dtype != dtype
            ):
                return None
            ep_ops.append(ResidualAdd(param_name=aux_inputs[0], dtype=dtype))
        elif tag == "residual_mul" and len(aux_inputs) == 1:
            aux_t = graph.tensors[aux_inputs[0]]
            if (
                len(aux_t.shape) != 2
                or aux_t.shape != cur_shape
                or aux_t.dtype != dtype
            ):
                return None
            ep_ops.append(ResidualMul(param_name=aux_inputs[0], dtype=dtype))
        elif tag == "relu" and not aux_inputs:
            ep_ops.append(ReLU(dtype=dtype))
        elif tag == "silu" and not aux_inputs:
            ep_ops.append(SiLU(dtype=dtype))
        elif tag == "gelu" and not aux_inputs:
            ep_ops.append(GELU(dtype=dtype))
        elif tag == "scale" and not aux_inputs:
            ep_ops.append(Scale(scale=float(op.attrs.get("scale", 1.0)), dtype=dtype))
        elif tag == "clamp" and not aux_inputs:
            ep_ops.append(
                Clamp(
                    lo=float(op.attrs.get("lo", 0.0)),
                    hi=float(op.attrs.get("hi", 6.0)),
                    dtype=dtype,
                )
            )
        elif (
            tag == "residual_rmsnorm"
            and is_last
            and not ep_ops
            and dtype == "bf16"
            and len(aux_inputs) == 2
        ):
            r_t, g_t = graph.tensors[aux_inputs[0]], graph.tensors[aux_inputs[1]]
            if (
                r_t.shape != cur_shape
                or r_t.dtype != "bf16"
                or g_t.shape != (row_width,)
                or g_t.dtype != "bf16"
            ):
                return None
            return FoldEpilogueSpec(
                kind="residual_rmsnorm",
                row_width=row_width,
                eps=float(op.attrs.get("eps", 1e-6)),
            )
        elif tag == "rmsnorm" and is_last and dtype == "bf16" and len(aux_inputs) == 1:
            g_t = graph.tensors[aux_inputs[0]]
            if g_t.shape != (row_width,) or g_t.dtype != "bf16":
                return None
            eps = float(op.attrs.get("eps", 1e-6))
            if len(ep_ops) == 1 and isinstance(ep_ops[0], ResidualAdd):
                return FoldEpilogueSpec(
                    kind="residual_rmsnorm", row_width=row_width, eps=eps
                )
            final_norm = ("rmsnorm", eps)
        elif (
            tag == "layernorm" and is_last and dtype == "bf16" and len(aux_inputs) == 2
        ):
            g_t, b_t = graph.tensors[aux_inputs[0]], graph.tensors[aux_inputs[1]]
            if (
                g_t.shape != (row_width,)
                or g_t.dtype != "bf16"
                or b_t.shape != (row_width,)
                or b_t.dtype != "bf16"
            ):
                return None
            final_norm = ("layernorm", float(op.attrs.get("eps", 1e-5)))
        else:
            return None
        cur = out_name

    if final_norm is not None:
        norm_kind, eps = final_norm
        return FoldEpilogueSpec(
            kind=norm_kind,
            row_width=row_width,
            eps=eps,
            ops=tuple(ep_ops),
        )
    if ep_ops:
        return FoldEpilogueSpec(
            kind="pointwise", row_width=row_width, ops=tuple(ep_ops)
        )
    return None


def default_gemm_allreduce_bindings(
    shape: tuple[int, int, int],
    nodes,
    reduction_rule: Reduction,
    *,
    dtype: str = "bf16",
):
    """Build standard tile sizes and contracts for an intra-node GEMM -> AllReduce."""
    m, n, k = shape
    ranks = tuple(range(len(nodes)))
    in_bytes = _INPUT_DTYPE_BYTES[dtype]
    out_bytes = _OUTPUT_DTYPE_BYTES[dtype]
    intervals = tuple(reduction_rule.expressions.keys())
    shard_bytes = (m * n // len(intervals)) * out_bytes
    sizes = {}
    for r in ranks:
        sizes[Tile("A", r, (0,))] = m * k * in_bytes
        sizes[Tile("B", r, (0,))] = n * k * in_bytes

    def gemm_footprint(op, layouts):
        a_name, b_name = op.inputs
        out_name = op.outputs[0]
        for tile in layouts[a_name]:
            r = tile.rank
            reads = (Tile(a_name, r, (0,)), Tile(b_name, r, (0,)))
            for interval in intervals:
                yield Tile(out_name, r, interval), reads, shard_bytes

    gemm_footprint._rocke_cache_id = (
        "default_gemm_allreduce_fp",
        tuple(shape),
        len(nodes),
        intervals,
        dtype,
    )
    return sizes, {f"{dtype}_gemm": Local(gemm_footprint), "trace": reduction_rule}


def default_reducescatter_bindings(
    shape: tuple[int, int, int],
    nodes,
    reduction_rule: Reduction,
    *,
    with_update: bool = True,
    dtype: str = "bf16",
):
    """Build standard tile sizes and contracts for GEMM -> ReduceScatter [-> Update]."""
    m, n, _k = shape
    ranks = len(nodes)
    out_bytes = _OUTPUT_DTYPE_BYTES[dtype]
    shard_bytes = (m * n // ranks) * out_bytes
    sizes, bindings = default_gemm_allreduce_bindings(
        shape, nodes, reduction_rule, dtype=dtype
    )
    if with_update:
        for r in range(ranks):
            sizes[Tile("W", r, (0,))] = shard_bytes

        def update_fp(op, layouts):
            for t in layouts["S"]:
                yield Tile("W_out", t.rank, (0,)), (
                    Tile("W", t.rank, (0,)),
                    t,
                ), shard_bytes

        update_fp._rocke_cache_id = (
            "default_reducescatter_update_fp",
            tuple(shape),
            ranks,
            dtype,
        )
        bindings["sharded_update"] = Local(update_fp)
    return sizes, bindings


def default_allgather_gemm_bindings(
    m_panel: int,
    n: int,
    k: int,
    nodes,
    *,
    dtype: str = "bf16",
):
    """Build standard tile sizes and contracts for AllGather -> GEMM."""
    ranks = len(nodes)
    elem_bytes = _INPUT_DTYPE_BYTES[dtype]
    panel_bytes = m_panel * k * elem_bytes
    out_panel_bytes = m_panel * n * elem_bytes
    sizes = {}
    for r in range(ranks):
        sizes[Tile("A_local", r, ())] = panel_bytes
        sizes[Tile("B", r, (0,))] = n * k * elem_bytes

    def panel_gemm_fp(op, layouts):
        for t in layouts["A_full"]:
            yield Tile("Y", t.rank, t.key), (
                t,
                Tile("B", t.rank, (0,)),
            ), out_panel_bytes

    panel_gemm_fp._rocke_cache_id = (
        "default_allgather_gemm_fp",
        m_panel,
        n,
        k,
        ranks,
        dtype,
    )
    return sizes, {f"{dtype}_panel_gemm": Local(panel_gemm_fp)}


def _serialize_cache_value(obj) -> tuple[bool, object]:
    """Serialize a contract or binding value for cache qualification.

    Returns ``(False, None)`` for opaque callables or objects without an
    explicit stable identifier so callers bypass cache reuse.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return True, obj
    if isinstance(obj, bytes):
        return True, ["bytes", obj.hex()]
    for attr in ("_rocke_cache_id", "cache_id", "fingerprint"):
        stable = getattr(obj, attr, None)
        if stable is not None and not callable(stable):
            ok, val = _serialize_cache_value(stable)
            if ok:
                return True, ["id", type(obj).__qualname__, val]
            return False, None
    if isinstance(obj, tuple):
        items = []
        for elem in obj:
            ok, val = _serialize_cache_value(elem)
            if not ok:
                return False, None
            items.append(val)
        return True, ["tuple", items]
    if isinstance(obj, list):
        items = []
        for elem in obj:
            ok, val = _serialize_cache_value(elem)
            if not ok:
                return False, None
            items.append(val)
        return True, ["list", items]
    if isinstance(obj, (set, frozenset)):
        items = []
        for elem in obj:
            ok, val = _serialize_cache_value(elem)
            if not ok:
                return False, None
            items.append(val)
        items.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return True, ["set", items]
    if isinstance(obj, dict):
        pairs = []
        for k, v in obj.items():
            ok_k, sk = _serialize_cache_value(k)
            ok_v, sv = _serialize_cache_value(v)
            if not (ok_k and ok_v):
                return False, None
            pairs.append([sk, sv])
        pairs.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True))
        return True, ["dict", pairs]
    if is_dataclass(obj) and not isinstance(obj, type):
        dc_items = []
        for f in dc_fields(obj):
            ok, val = _serialize_cache_value(getattr(obj, f.name))
            if not ok:
                return False, None
            dc_items.append([f.name, val])
        return True, [
            "dc",
            f"{type(obj).__module__}.{type(obj).__qualname__}",
            dc_items,
        ]
    return False, None


def _factory_cache_identity(
    factories: dict,
    *,
    native: str,
    hsaco_digests: dict,
) -> tuple[bool, list, dict]:
    """Build a stable cache descriptor and live-reference map for factories.

    Any accelerated (non-native) factory without an explicit stable identifier
    and without declared ``hsaco_digests`` disables cache reuse. When
    ``hsaco_digests`` are supplied alongside an opaque factory callable, the
    live callable is retained with the cache entry and compared by object
    identity on lookup so releasing and reallocating a callable at the same
    address can never reuse a stale qualification.
    """
    if not factories:
        return True, [], {}
    entries = []
    opaque_factories: dict = {}
    for name in sorted(factories):
        fn = factories[name]
        stable_val = None
        for attr in ("_rocke_cache_id", "cache_id", "fingerprint"):
            cand = getattr(fn, attr, None)
            if cand is not None and not callable(cand):
                ok, ser = _serialize_cache_value(cand)
                if not ok:
                    return False, [], {}
                stable_val = ["id", ser]
                break
        if stable_val is None:
            if name != native and not hsaco_digests:
                return False, [], {}
            stable_val = ["opaque"]
            opaque_factories[name] = fn
        entries.append([name, stable_val])
    return True, entries, opaque_factories


def _contract_fingerprint(
    graph: FusionGraph,
    contracts,
    bindings,
    hsaco_digests=None,
    factory_identity=None,
) -> tuple[str | None, bool]:
    ok_c, ser_contracts = _serialize_cache_value(dict(contracts or {}))
    ok_b, ser_bindings = _serialize_cache_value(dict(bindings or {}))
    if not (ok_c and ok_b):
        return None, False
    ser_ops = []
    for op in graph.topological_ops():
        ok_a, ser_attrs = _serialize_cache_value(dict(op.attrs or {}))
        if not ok_a:
            return None, False
        ser_ops.append(
            (op.name, op.kind, op.inputs, op.outputs, ser_attrs, op.side_effects)
        )
    ser_digests = sorted((str(k), str(v)) for k, v in (hsaco_digests or {}).items())
    payload = {
        "ops": ser_ops,
        "tensors": {
            name: (tuple(t.shape), t.dtype, t.layout, tuple(t.strides))
            for name, t in sorted(graph.tensors.items())
        },
        "inputs": tuple(graph.inputs),
        "outputs": tuple(graph.outputs),
        "contracts": ser_contracts,
        "bindings": ser_bindings,
        "hsaco_digests": ser_digests,
        "factories": factory_identity or [],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    return digest, True


def _is_rank_major_allgather_contract(
    ag_op: FusionOp,
    *,
    ranks: int,
    contracts: dict | None,
) -> bool:
    """Return True iff ``ag_op``'s contract matches rank-major panel order."""
    if not contracts or ag_op.name not in contracts:
        return True
    ag_contract = contracts[ag_op.name]
    if not isinstance(ag_contract, Exchange):
        return False
    if ag_contract.routes is None:
        return True
    if not isinstance(ag_contract.routes, dict) or len(ag_op.inputs) != 1:
        return False
    src_tensor = ag_op.inputs[0]
    expected = {
        Tile(src_tensor, src, ()): {(dst, (src,)) for dst in range(ranks)}
        for src in range(ranks)
    }
    if set(ag_contract.routes) != set(expected):
        return False
    for src_tile, dst_pairs in ag_contract.routes.items():
        dst_list = list(dst_pairs)
        if len(dst_list) != ranks or set(dst_list) != expected[src_tile]:
            return False
    return True


def _extract_pattern(graph: FusionGraph, *, ranks: int, contracts: dict | None = None):
    ops = list(graph.topological_ops())
    # 1. GEMM -> AllReduce
    if len(ops) == 2 and _is_gemm_op(ops[0]) and ops[1].kind == "all_reduce":
        gemm_op, ar_op = ops
        if (
            ar_op.side_effects
            or len(ar_op.inputs) != 1
            or len(ar_op.outputs) != 1
            or gemm_op.outputs != ar_op.inputs
            or ar_op.outputs != tuple(graph.outputs)
        ):
            return (
                None,
                None,
                None,
                "intermediate tensor is not privately consumed by AllReduce or output mismatch",
            )
        a_t, b_t = graph.tensors[gemm_op.inputs[0]], graph.tensors[gemm_op.inputs[1]]
        c_t, y_t = graph.tensors[gemm_op.outputs[0]], graph.tensors[ar_op.outputs[0]]
        if any(len(t.shape) != 2 for t in (a_t, b_t, c_t, y_t)):
            return None, None, None, "GEMM -> AllReduce requires 2-D tensors"
        if any(not _is_row_major_contiguous(t) for t in (a_t, b_t, c_t, y_t)):
            return (
                None,
                None,
                None,
                "GEMM -> AllReduce portfolio requires row-major contiguous tensors",
            )
        if a_t.dtype != b_t.dtype or c_t.dtype != y_t.dtype:
            return None, None, None, "inconsistent GEMM -> AllReduce tensor dtypes"
        dtype = _normalize_gemm_dtype(a_t.dtype, c_t.dtype)
        if dtype not in SUPPORTED_DISTRIBUTED_DTYPES:
            return (
                None,
                None,
                None,
                f"unsupported GEMM -> AllReduce dtype ({a_t.dtype} -> {c_t.dtype})",
            )
        m, k = a_t.shape
        n, kb = b_t.shape
        if k != kb or c_t.shape != (m, n) or y_t.shape != (m, n):
            return None, None, None, "inconsistent GEMM -> AllReduce tensor shapes"
        return "gemm_allreduce", (m, n, k), dtype, None

    # 2. GEMM -> ReduceScatter [-> arbitrary row-wise consumer chain]
    if len(ops) >= 2 and _is_gemm_op(ops[0]) and ops[1].kind == "reduce_scatter":
        gemm_op, rs_op = ops[0], ops[1]
        trailing = ops[2:]
        if (
            rs_op.side_effects
            or len(rs_op.inputs) != 1
            or len(rs_op.outputs) != 1
            or gemm_op.outputs != rs_op.inputs
        ):
            return None, None, None, "GEMM output is not consumed by ReduceScatter"
        a_t, b_t = graph.tensors[gemm_op.inputs[0]], graph.tensors[gemm_op.inputs[1]]
        c_t = graph.tensors[gemm_op.outputs[0]]
        rs_t = graph.tensors[rs_op.outputs[0]]
        if any(len(t.shape) != 2 for t in (a_t, b_t, c_t, rs_t)):
            return None, None, None, "GEMM -> ReduceScatter requires 2-D tensors"
        if any(not _is_row_major_contiguous(t) for t in (a_t, b_t, c_t, rs_t)):
            return (
                None,
                None,
                None,
                "GEMM -> ReduceScatter portfolio requires row-major contiguous tensors",
            )
        if a_t.dtype != b_t.dtype:
            return None, None, None, "inconsistent GEMM -> ReduceScatter input dtypes"
        dtype = _normalize_gemm_dtype(a_t.dtype, c_t.dtype)
        if dtype not in SUPPORTED_DISTRIBUTED_DTYPES:
            return (
                None,
                None,
                None,
                f"unsupported GEMM -> ReduceScatter dtype ({a_t.dtype} -> {c_t.dtype})",
            )
        m, k = a_t.shape
        n, kb = b_t.shape
        if k != kb or c_t.shape != (m, n):
            return None, None, None, "inconsistent GEMM -> ReduceScatter tensor shapes"
        if ranks < 1 or m % ranks != 0 or rs_t.shape != (m // ranks, n):
            return (
                None,
                None,
                None,
                f"ReduceScatter output shape {rs_t.shape} disagrees with expected ({m // max(ranks, 1)}, {n})",
            )
        if rs_t.dtype != c_t.dtype:
            return (
                None,
                None,
                None,
                f"ReduceScatter output dtype {rs_t.dtype!r} disagrees with GEMM output dtype {c_t.dtype!r}",
            )
        expected_outputs = trailing[-1].outputs if trailing else rs_op.outputs
        if tuple(graph.outputs) != expected_outputs:
            return (
                None,
                None,
                None,
                f"GEMM -> ReduceScatter portfolio does not support extra exported outputs {graph.outputs}",
            )
        if trailing and not all(_is_rowwise_op(op) for op in trailing):
            return (
                None,
                None,
                None,
                "unsupported non-rowwise trailing op after ReduceScatter",
            )
        for t_op in trailing:
            if len(t_op.outputs) != 1:
                return None, None, None, "trailing op must have a single output"
            t_out = graph.tensors[t_op.outputs[0]]
            if t_out.shape != (m // ranks, n):
                return (
                    None,
                    None,
                    None,
                    f"trailing op {t_op.name!r} output shape {t_out.shape} disagrees with sharded ({m // ranks}, {n})",
                )
        if trailing and any(
            not _is_row_major_contiguous(graph.tensors[name])
            for op in trailing
            for name in (*op.inputs, *op.outputs)
        ):
            return (
                None,
                None,
                None,
                "non-contiguous tensor layout in ReduceScatter consumer chain",
            )
        trailing_kernels = tuple(op.attrs.get("kernel") for op in trailing)
        if trailing_kernels in (("residual_rmsnorm",), ("residual_add", "rmsnorm")):
            if dtype != "bf16":
                return (
                    None,
                    None,
                    None,
                    "super-fused SP ReduceScatter+RMSNorm requires BF16",
                )
            return "gemm_sp_reducescatter_norm", (m, n, k), dtype, None
        if not trailing or trailing_kernels == ("sharded_update",):
            return "gemm_reducescatter", (m, n, k), dtype, None
        return "gemm_reducescatter_sharded", (m, n, k), dtype, None

    # 3. AllGather -> GEMM
    if len(ops) == 2 and ops[0].kind == "all_gather" and _is_gemm_op(ops[1]):
        ag_op, gemm_op = ops
        if (
            ag_op.side_effects
            or len(ag_op.inputs) != 1
            or len(ag_op.outputs) != 1
            or ag_op.outputs[0] != gemm_op.inputs[0]
            or gemm_op.outputs != tuple(graph.outputs)
        ):
            return None, None, None, "AllGather output is not consumed by GEMM"
        a_local = graph.tensors[ag_op.inputs[0]]
        a_full = graph.tensors[ag_op.outputs[0]]
        b_t = graph.tensors[gemm_op.inputs[1]]
        y_t = graph.tensors[gemm_op.outputs[0]]
        if any(len(t.shape) != 2 for t in (a_local, a_full, b_t, y_t)):
            return None, None, None, "AllGather -> GEMM requires 2-D tensors"
        if any(not _is_row_major_contiguous(t) for t in (a_local, a_full, b_t, y_t)):
            return (
                None,
                None,
                None,
                "AllGather -> GEMM portfolio requires row-major contiguous tensors",
            )
        if any(t.dtype != "bf16" for t in (a_local, a_full, b_t, y_t)):
            return None, None, None, "AllGather -> GEMM portfolio requires BF16 tensors"
        m_full, k = a_full.shape
        n, kb = b_t.shape
        if (
            ranks < 1
            or m_full % ranks != 0
            or a_local.shape != (m_full // ranks, k)
            or k != kb
            or y_t.shape != (m_full, n)
        ):
            return None, None, None, "inconsistent AllGather -> GEMM tensor shapes"
        if not _is_rank_major_allgather_contract(
            ops[0], ranks=ranks, contracts=contracts
        ):
            return (
                None,
                None,
                None,
                "AllGather -> GEMM Exchange contract specifies a non-rank-major route",
            )
        return "allgather_gemm", (m_full, n, k), "bf16", None

    return None, None, None, "graph does not match a supported portfolio composition"


def _select_spec_for_pattern(
    pattern: str,
    shape: tuple[int, int, int],
    *,
    ranks: int,
    dtype: str,
    arch: str,
    pipelined: bool,
    fold_epilogue: FoldEpilogueSpec | None = None,
):
    m, n, k = shape
    if pattern == "gemm_allreduce":
        return select_gemm_allreduce_spec(
            m, n, k, ranks=ranks, dtype=dtype, pipelined=pipelined, arch=arch
        )
    if pattern in ("gemm_reducescatter", "gemm_reducescatter_sharded"):
        ep = fold_epilogue if fold_epilogue is not None else "none"
        return select_gemm_allreduce_spec(
            m,
            n,
            k,
            ranks=ranks,
            dtype=dtype,
            pipelined=(True if fold_epilogue is not None else pipelined),
            arch=arch,
            collective="reduce_scatter",
            fold_epilogue=ep,
        )
    if pattern == "gemm_sp_reducescatter_norm":
        ep = fold_epilogue if fold_epilogue is not None else "residual_rmsnorm"
        return select_gemm_allreduce_spec(
            m,
            n,
            k,
            ranks=ranks,
            dtype="bf16",
            pipelined=True,
            arch=arch,
            collective="reduce_scatter",
            fold_epilogue=ep,
        )
    if pattern == "allgather_gemm":
        return select_allgather_gemm_spec(m, n, k, ranks=ranks, arch=arch)
    return None


@dataclass
class CompiledPortfolio:
    spec_summary: dict
    planner_choice: str
    planner_reason: str
    output_placement: str
    cache_key: tuple
    cache_hit: bool
    candidates: tuple
    chosen_backend: str
    fallback_reason: str | None
    calibration_us: dict
    hsaco_digests: dict
    launch: object
    selected_spec: object = None

    @property
    def executable(self) -> bool:
        return self.launch is not None

    def __call__(self):
        if self.launch is None:
            raise RuntimeError(
                "planning-only CompiledPortfolio has no bound launch callable; "
                "pass factories={...} to compile_portfolio for execution"
            )
        return self.launch()

    def build_module(self, *, arch: str | None = None):
        """Build the ``KernelModule`` for ``selected_spec`` (or ``None`` on fallback)."""
        if self.selected_spec is None:
            return None
        target_arch = arch or self.spec_summary.get("arch", "gfx950")
        if isinstance(self.selected_spec, GemmAllReduceSpec):
            return build_gemm_allreduce(self.selected_spec, arch=target_arch)
        if isinstance(self.selected_spec, AllGatherGemmSpec):
            return build_allgather_gemm(self.selected_spec, arch=target_arch)
        return None

    def trace(self) -> dict:
        return {
            "spec_summary": self.spec_summary,
            "planner_choice": self.planner_choice,
            "planner_reason": self.planner_reason,
            "output_placement": self.output_placement,
            "cache_key": list(self.cache_key),
            "cache_hit": self.cache_hit,
            "candidates": list(self.candidates),
            "chosen_backend": self.chosen_backend,
            "fallback_reason": self.fallback_reason,
            "calibration_us": dict(self.calibration_us),
            "hsaco_digests": dict(self.hsaco_digests),
        }


class PortfolioCache:
    """Reuse calibrated backend selections across compatible calls."""

    def __init__(self) -> None:
        self._entries: dict = {}

    def get(self, key):
        return self._entries.get(key)

    def put(self, key, value) -> None:
        self._entries[key] = value

    def __len__(self) -> int:
        return len(self._entries)


def compile_portfolio(
    graph: FusionGraph,
    sizes,
    contracts,
    machine: Machine,
    *,
    bindings=None,
    output_placement: str = "registered",
    providers=None,
    factories=None,
    calibrate=None,
    cache: PortfolioCache | None = None,
    hsaco_digests=None,
    allow_sp_rewrite: bool = False,
    arch: str = "gfx950",
    pipelined: bool = False,
) -> CompiledPortfolio:
    """Compile a rocKE FusionGraph through ``compile_distributed`` and bind a calibrated backend."""
    if output_placement not in PLACEMENTS:
        raise ValueError(
            f"unknown output_placement {output_placement!r}; expected one of {PLACEMENTS}"
        )
    bindings = bindings or {}
    contracts = contracts or {}
    providers = providers or {}
    factories_provided = factories is not None
    factories = dict(factories) if factories_provided else {}
    hsaco_digests = dict(hsaco_digests or {})

    nodes = tuple(machine.nodes)
    ranks = len(nodes)
    active_graph, rewrite_info = optimize_distributed_graph(
        graph,
        ranks=ranks,
        allow_sharded_output=allow_sp_rewrite,
        contracts=contracts,
        bindings=bindings,
    )
    pattern, shape, dtype, pattern_err = _extract_pattern(
        active_graph, ranks=ranks, contracts=contracts
    )
    extracted_epilogue: FoldEpilogueSpec | None = None
    if (
        pattern in ("gemm_sp_reducescatter_norm", "gemm_reducescatter_sharded")
        and shape is not None
        and dtype is not None
    ):
        active_ops = list(active_graph.topological_ops())
        extracted_epilogue = extract_fold_epilogue(
            active_graph,
            active_ops[1].outputs[0],
            active_ops[2:],
            row_width=shape[1],
            dtype=dtype,
        )
    active_contracts = dict(contracts)
    active_bindings = dict(bindings)
    if rewrite_info["rewritten"]:
        active_op_names = {op.name for op in active_graph.topological_ops()}
        active_contracts = {
            k: v for k, v in active_contracts.items() if k in active_op_names
        }
        for op in active_graph.topological_ops():
            if op.kind not in ("all_reduce", "reduce_scatter"):
                continue
            want_rep = op.kind == "all_reduce"
            orig_op = graph.ops.get(op.name)
            if orig_op is not None and orig_op.kind != op.kind:
                if op.name in active_contracts and isinstance(
                    active_contracts[op.name], Reduction
                ):
                    active_contracts[op.name] = dc_replace(
                        active_contracts[op.name], replicate=want_rep
                    )
                else:
                    ref_key = op.attrs.get("reduction_reference")
                    if ref_key is not None and isinstance(
                        active_bindings.get(ref_key), Reduction
                    ):
                        active_contracts[op.name] = dc_replace(
                            active_bindings[ref_key], replicate=want_rep
                        )
    plan = compile_distributed(
        active_graph, sizes, active_contracts, machine, bindings=active_bindings
    )

    if plan.choice == "reference" or any(
        op.side_effects for op in active_graph.topological_ops()
    ):
        native = "native-reference"
    elif pattern == "gemm_sp_reducescatter_norm":
        native = NATIVE_TP_NORM
    elif pattern == "gemm_reducescatter_sharded":
        native = NATIVE_TP_SHARDED
    elif pattern == "gemm_reducescatter":
        native = NATIVE_RS
    elif pattern == "allgather_gemm":
        native = NATIVE_AG_GEMM
    else:
        active_ops_list = list(active_graph.topological_ops())
        collectives = [
            op.kind
            for op in active_ops_list
            if op.kind in ("all_reduce", "reduce_scatter", "all_gather", "all_to_allv")
        ]
        if collectives == ["reduce_scatter"]:
            rs_idx = next(
                i for i, op in enumerate(active_ops_list) if op.kind == "reduce_scatter"
            )
            trailing = active_ops_list[rs_idx + 1 :]
            expected_rs_out = (
                trailing[-1].outputs if trailing else active_ops_list[rs_idx].outputs
            )
            if (
                rs_idx == 1
                and _is_gemm_op(active_ops_list[0])
                and len(active_ops_list[0].outputs) == 1
                and active_ops_list[0].outputs == active_ops_list[1].inputs
                and tuple(active_graph.outputs) == expected_rs_out
            ):
                if any(
                    op.attrs.get("kernel")
                    in ("rmsnorm", "layernorm", "residual_rmsnorm")
                    for op in trailing
                ):
                    native = NATIVE_TP_NORM
                elif trailing and not (
                    len(trailing) == 1
                    and trailing[0].kind == "pointwise_same_layout"
                    and trailing[0].name == "update"
                ):
                    native = NATIVE_TP_SHARDED
                else:
                    native = NATIVE_RS
            else:
                native = "native-reference"
        elif collectives == ["all_gather"]:
            if (
                len(active_ops_list) == 2
                and active_ops_list[0].kind == "all_gather"
                and _is_gemm_op(active_ops_list[1])
                and len(active_ops_list[0].outputs) == 1
                and active_ops_list[0].outputs[0] == active_ops_list[1].inputs[0]
                and active_ops_list[1].outputs == tuple(active_graph.outputs)
                and _is_rank_major_allgather_contract(
                    active_ops_list[0], ranks=ranks, contracts=active_contracts
                )
            ):
                native = NATIVE_AG_GEMM
            else:
                native = "native-reference"
        elif collectives == ["all_reduce"]:
            if (
                len(active_ops_list) == 2
                and _is_gemm_op(active_ops_list[0])
                and active_ops_list[1].kind == "all_reduce"
                and len(active_ops_list[0].outputs) == 1
                and active_ops_list[0].outputs == active_ops_list[1].inputs
                and active_ops_list[1].outputs == tuple(active_graph.outputs)
            ):
                native = (
                    NATIVE_REGISTERED
                    if output_placement == "registered"
                    else NATIVE_ORDINARY
                )
            else:
                native = "native-reference"
        else:
            native = "native-reference"

    provider_id = providers.get("fingerprint", "none")
    ok_f, factory_id, opaque_factories = _factory_cache_identity(
        factories, native=native, hsaco_digests=hsaco_digests
    )
    contract_id, ok_contract = _contract_fingerprint(
        active_graph,
        active_contracts,
        active_bindings,
        hsaco_digests=hsaco_digests,
        factory_identity=factory_id,
    )
    cacheable = ok_f and ok_contract
    cache_key = (
        pattern,
        shape,
        dtype,
        nodes,
        output_placement,
        contract_id,
        provider_id,
        arch,
        bool(pipelined),
    )
    spec_summary = {
        "pattern": pattern,
        "ops": [op.kind for op in active_graph.topological_ops()],
        "shape": list(shape) if shape else None,
        "dtype": dtype,
        "ranks": ranks,
        "nodes": len(set(nodes)),
        "arch": arch,
        "output_placement": output_placement,
        "rewrite": rewrite_info,
        "super_fused": extracted_epilogue is not None,
        "fold_epilogue": (
            {
                "kind": extracted_epilogue.kind,
                "ops": [op.tag() for op in extracted_epilogue.ops],
            }
            if extracted_epilogue is not None
            else None
        ),
    }

    fallback_reason: str | None = None
    selected_spec = None
    base_arch = arch.split(":", 1)[0].split("-", 1)[0]

    if plan.choice == "reference":
        fallback_reason = f"planner returned reference: {plan.reason}"
    elif pattern_err is not None:
        fallback_reason = pattern_err
    elif ranks < 2 or not _is_pow2(ranks) or len(set(nodes)) != 1:
        fallback_reason = f"portfolio requires one intra-node power-of-two communicator, got nodes={nodes}"
    elif base_arch not in SUPPORTED_SDMA_ARCHES:
        fallback_reason = (
            f"unsupported target arch {arch!r} for SDMA portfolio; "
            f"supported: {SUPPORTED_SDMA_ARCHES}"
        )
    elif not providers.get("sdma_available", False):
        fallback_reason = providers.get("sdma_reason") or "SDMA provider unavailable"
    elif not providers.get("uncached_window", False):
        fallback_reason = (
            "SDMA portfolio requires verified HIP_UNCACHED windows on all ranks"
        )
    else:
        assert pattern is not None and shape is not None and dtype is not None
        try:
            selected_spec = _select_spec_for_pattern(
                pattern,
                shape,
                ranks=ranks,
                dtype=dtype,
                arch=arch,
                pipelined=pipelined,
                fold_epilogue=extracted_epilogue,
            )
        except ValueError as exc:
            if (
                extracted_epilogue is not None
                and pattern == "gemm_reducescatter_sharded"
            ):
                # Epilogue incompatible with tile/vector constraints -> keep ReduceScatter unfused
                spec_summary["super_fused"] = False
                spec_summary["fold_epilogue"] = None
                try:
                    selected_spec = _select_spec_for_pattern(
                        pattern,
                        shape,
                        ranks=ranks,
                        dtype=dtype,
                        arch=arch,
                        pipelined=pipelined,
                        fold_epilogue=None,
                    )
                except ValueError as exc2:
                    fallback_reason = f"spec selection rejected shape/dtype: {exc2}"
            else:
                fallback_reason = f"spec selection rejected shape/dtype: {exc}"

    if factories_provided:
        if native not in factories or not callable(factories[native]):
            raise ValueError(
                f"native fallback {native!r} must be a callable in factories"
            )
        for cand_name, cand_fn in factories.items():
            if not callable(cand_fn):
                raise TypeError(
                    f"factory for backend {cand_name!r} must be callable, got {type(cand_fn).__name__}"
                )

    if fallback_reason is not None:
        candidates: tuple[str, ...] = (native,)
        chosen = native
        cal_us: dict = {}
        cache_hit = False
    else:
        if pattern == "gemm_allreduce":
            candidates = (
                (NATIVE_REGISTERED, BULK_REGISTERED, FUSED_REGISTERED)
                if output_placement == "registered"
                else (NATIVE_ORDINARY, BULK_ORDINARY, FUSED_ORDINARY)
            )
        elif pattern == "gemm_sp_reducescatter_norm":
            candidates = (NATIVE_TP_NORM, FUSED_SP_NORM)
        elif pattern == "gemm_reducescatter_sharded":
            candidates = (NATIVE_TP_SHARDED, FUSED_RS_SHARDED)
        elif pattern == "gemm_reducescatter":
            candidates = (NATIVE_RS, BULK_RS, FUSED_RS)
        else:
            candidates = (NATIVE_AG_GEMM, SDMA_SEQ_AG_GEMM, SDMA_OV_AG_GEMM)

        candidates = tuple(c for c in candidates if not factories or c in factories)
        if native not in candidates:
            raise ValueError(f"native fallback {native!r} must be present in factories")
        cached = cache.get(cache_key) if (cache is not None and cacheable) else None
        cached_opaque = cached.get("opaque_factories", {}) if cached is not None else {}
        opaque_match = set(cached_opaque.keys()) == set(
            opaque_factories.keys()
        ) and all(cached_opaque[k] is opaque_factories[k] for k in opaque_factories)
        if cached is not None and cached["chosen"] in candidates and opaque_match:
            chosen = cached["chosen"]
            cal_us = dict(cached["calibration_us"])
            cache_hit = True
        else:
            cache_hit = False
            if calibrate is None:
                chosen = native
                cal_us = {}
                fallback_reason = (
                    "no calibration callback provided; using native fallback"
                )
            else:
                cal_us = dict(calibrate(candidates))
                eligible = {
                    k: float(v)
                    for k, v in cal_us.items()
                    if k in candidates
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                    and v > 0
                }
                if not eligible:
                    chosen = native
                    fallback_reason = "no candidate qualified during calibration; using native fallback"
                else:
                    chosen = min(eligible, key=eligible.get)
                if cache is not None and cacheable and fallback_reason is None:
                    cache.put(
                        cache_key,
                        {
                            "chosen": chosen,
                            "calibration_us": cal_us,
                            "opaque_factories": dict(opaque_factories),
                        },
                    )

    launch = factories.get(chosen)
    return CompiledPortfolio(
        spec_summary=spec_summary,
        planner_choice=plan.choice,
        planner_reason=plan.reason,
        output_placement=output_placement,
        cache_key=cache_key,
        cache_hit=cache_hit,
        candidates=candidates,
        chosen_backend=chosen,
        fallback_reason=fallback_reason,
        calibration_us=cal_us,
        hsaco_digests=hsaco_digests,
        launch=launch,
        selected_spec=selected_spec,
    )


# ---------------------------------------------------------------------
# Standard rocKE dispatcher family surface (CandidateRegistry + sweep)
# ---------------------------------------------------------------------

_DISTRIBUTED_FAMILY = "distributed_sdma"
DISTRIBUTED_ABI_VERSION = "hipkg-distributed-sdma/v1"
DISTRIBUTED_DIM_VOCABULARY = ("m", "n", "k", "ranks")
_DISTRIBUTED_COLLECTIVES = ("all_reduce", "reduce_scatter", "all_gather_gemm")
_DISTRIBUTED_ARCHES = tuple(sorted(SUPPORTED_SDMA_ARCHES))
_DISTRIBUTED_DTYPES = tuple(sorted(SUPPORTED_DISTRIBUTED_DTYPES))


def _norm_dist_dtype(dtype: str) -> str:
    d = str(dtype).lower()
    return {
        "f16": "fp16",
        "float16": "fp16",
        "f32": "fp32",
        "float32": "fp32",
        "f64": "fp64",
        "float64": "fp64",
        "bfloat16": "bf16",
    }.get(d, d)


@dataclass(frozen=True)
class DistributedRequest(OperatorRequest):
    """Normalized distributed GEMM + collective dispatch request."""

    m: int
    n: int
    k: int
    ranks: int
    arch: str = "gfx950"
    collective: str = (
        "all_reduce"  # "all_reduce" | "reduce_scatter" | "all_gather_gemm"
    )
    op: str = "distributed_gemm"
    dtype: str = "bf16"
    fold_epilogue: str = "none"
    algorithm: str = "auto"
    spec_id: str = "auto"

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = _norm_dist_dtype(self.dtype)
        d["collective"] = self.collective.lower()
        d["arch"] = self.arch.split(":", 1)[0].lower()
        return d

    def dims(self) -> dict[str, int]:
        return {
            "m": int(self.m),
            "n": int(self.n),
            "k": int(self.k),
            "ranks": int(self.ranks),
        }


def _distributed_request_errors(req: OperatorRequest) -> list[str]:
    if not isinstance(req, DistributedRequest):
        return [f"expected DistributedRequest, got {type(req).__name__}"]
    errs: list[str] = []
    if req.m <= 0 or req.n <= 0 or req.k <= 0:
        errs.append(f"m, n, k must be positive, got ({req.m}, {req.n}, {req.k})")
    if req.ranks < 2 or not _is_pow2(req.ranks):
        errs.append(f"ranks must be a power of 2 >= 2, got {req.ranks}")
    if req.collective.lower() not in _DISTRIBUTED_COLLECTIVES:
        errs.append(
            f"unsupported collective {req.collective!r}; expected one of {_DISTRIBUTED_COLLECTIVES}"
        )
    if _norm_dist_dtype(req.dtype) not in SUPPORTED_DISTRIBUTED_DTYPES:
        errs.append(f"unsupported dtype {req.dtype!r}")
    base_arch = req.arch.split(":", 1)[0].lower()
    if base_arch not in SUPPORTED_SDMA_ARCHES:
        errs.append(
            f"unsupported arch {req.arch!r}; expected one of {_DISTRIBUTED_ARCHES}"
        )
    return errs


def _dist_grid(spec: object, _req: OperatorRequest) -> tuple[int, int, int]:
    if isinstance(spec, AllGatherGemmSpec):
        g = spec.grid
        return (int(g[0]), int(g[1]), int(g[2]))
    assert isinstance(spec, GemmAllReduceSpec)
    g = (spec.gemm_fused or spec.gemm_plain).grid
    return (int(g[0]), int(g[1]), int(g[2]))


def _dist_block(spec: object) -> tuple[int, int, int]:
    if isinstance(spec, AllGatherGemmSpec):
        return (int(spec.gemm.block_size), 1, 1)
    assert isinstance(spec, GemmAllReduceSpec)
    g = spec.gemm_fused or spec.gemm_plain
    return (int(g.block_size), 1, 1)


def _dist_build(spec: object, arch: str):
    if isinstance(spec, AllGatherGemmSpec):
        return build_allgather_gemm(spec, arch=arch)
    assert isinstance(spec, GemmAllReduceSpec)
    return build_gemm_allreduce(spec, arch=arch)


def _make_distributed_candidate(
    *,
    collective: str,
    spec_id: str,
    algorithm: str,
    priority: int,
    pipelined: bool = True,
    gather_wire_dtype: str = "native",
    dtypes: tuple[str, ...] = _DISTRIBUTED_DTYPES,
    opt_in: bool = False,
) -> KernelCandidate:
    name = f"{_DISTRIBUTED_FAMILY}_{spec_id}"

    def _select_spec(req: DistributedRequest):
        dt = _norm_dist_dtype(req.dtype)
        if collective == "all_gather_gemm":
            return select_allgather_gemm_spec(
                req.m, req.n, req.k, ranks=req.ranks, arch=req.arch
            )
        return select_gemm_allreduce_spec(
            req.m,
            req.n,
            req.k,
            ranks=req.ranks,
            dtype=dt,
            pipelined=pipelined,
            arch=req.arch,
            gather_wire_dtype=gather_wire_dtype,
            collective=collective,
            fold_epilogue=req.fold_epilogue,
        )

    def support(req: OperatorRequest) -> tuple[bool, str]:
        errors = _distributed_request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, DistributedRequest)
        if req.collective.lower() != collective:
            return (
                False,
                f"candidate collective {collective!r} != request {req.collective!r}",
            )
        if _norm_dist_dtype(req.dtype) not in dtypes:
            return False, f"candidate {name} does not support dtype {req.dtype!r}"
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        try:
            _select_spec(req)
        except ValueError as exc:
            return False, str(exc)
        return True, ""

    def select(req: OperatorRequest):
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, DistributedRequest)
        return _select_spec(req)

    candidate = KernelCandidate(
        name=name,
        family=_DISTRIBUTED_FAMILY,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=DISTRIBUTED_ABI_VERSION,
        priority=priority,
        capability=Capability(arches=_DISTRIBUTED_ARCHES, dtypes=dtypes),
        _supports=support,
        select_spec=select,
        signature=lambda _spec: (),
        grid=_dist_grid,
        block=_dist_block,
        sweep_space=lambda req: (select(req),) if candidate.admits(req)[0] else (),
        build=_dist_build,
        opt_in=opt_in,
    )
    return candidate


def _build_distributed_registry() -> CandidateRegistry:
    reg = CandidateRegistry(
        _DISTRIBUTED_FAMILY,
        dim_vocabulary=DISTRIBUTED_DIM_VOCABULARY,
        require_build=True,
    )
    reg.extend(
        (
            _make_distributed_candidate(
                collective="all_reduce",
                spec_id="all_reduce_pipelined",
                algorithm="all_reduce_pipelined",
                priority=10,
                pipelined=True,
            ),
            _make_distributed_candidate(
                collective="all_reduce",
                spec_id="all_reduce_bulk",
                algorithm="all_reduce_bulk",
                priority=20,
                pipelined=False,
                opt_in=True,
            ),
            _make_distributed_candidate(
                collective="all_reduce",
                spec_id="all_reduce_fp8_gather",
                algorithm="all_reduce_fp8_gather",
                priority=25,
                pipelined=True,
                gather_wire_dtype="fp8",
                dtypes=("bf16",),
                opt_in=True,
            ),
            _make_distributed_candidate(
                collective="reduce_scatter",
                spec_id="reduce_scatter_pipelined",
                algorithm="reduce_scatter_pipelined",
                priority=10,
                pipelined=True,
            ),
            _make_distributed_candidate(
                collective="all_gather_gemm",
                spec_id="all_gather_gemm_pipelined",
                algorithm="all_gather_gemm_pipelined",
                priority=10,
                dtypes=("bf16",),
            ),
        )
    )
    return reg


DISTRIBUTED_REGISTRY = _build_distributed_registry()


def distributed_candidates() -> tuple[KernelCandidate, ...]:
    return DISTRIBUTED_REGISTRY.candidates()


def _distributed_kernel_id(
    req: DistributedRequest, candidate: KernelCandidate, spec: object
) -> KernelId:
    request_hash = stable_json_hash(req.normalized(), n=16)
    spec_hash = stable_json_hash(asdict(spec), n=16)
    return KernelId(
        op=req.op,
        family=_DISTRIBUTED_FAMILY,
        candidate=candidate.name,
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
        arch=req.arch,
        abi_version=candidate.abi_version,
        request_hash=request_hash,
        spec_hash=spec_hash,
    )


def registered_distributed_combos(
    req: OperatorRequest,
) -> tuple[tuple[KernelCandidate, object], ...]:
    """Every registered distributed candidate that can launch ``req``."""
    if _distributed_request_errors(req):
        return ()
    return DISTRIBUTED_REGISTRY.combos(req)


def distributed_sweep_space(req: OperatorRequest) -> Sequence[object]:
    if _distributed_request_errors(req):
        return ()
    return DISTRIBUTED_REGISTRY.sweep_space(req)


def dispatch_distributed_all(req: DistributedRequest) -> tuple[DispatchResult, ...]:
    """Every eligible distributed candidate for ``req``, including opt-in variants."""
    if _distributed_request_errors(req):
        return ()
    return DISTRIBUTED_REGISTRY.dispatch_all(req, kernel_id=_distributed_kernel_id)


def dispatch_distributed(
    req: DistributedRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """Select a registered distributed candidate for ``req``."""
    candidate = DISTRIBUTED_REGISTRY.select(req, ranker=ranker)
    spec = candidate.select_spec(req)
    kid = _distributed_kernel_id(req, candidate, spec)
    return DispatchResult(
        request=req,
        candidate=candidate,
        spec=spec,
        kernel_id=kid,
        grid=candidate.grid(spec, req),
        block=candidate.block(spec),
        signature=tuple(candidate.signature(spec)),
        explanation=(
            f"selected {candidate.name} for {req.collective} on {req.arch}",
            f"algorithm={candidate.algorithm}",
            f"spec_id={candidate.spec_id}",
            f"spec_hash={kid.spec_hash}",
            f"request_hash={kid.request_hash}",
        ),
    )
