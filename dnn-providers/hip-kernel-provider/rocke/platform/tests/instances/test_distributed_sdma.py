# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only spec, IR-verification, portable-IR serialization, and portfolio tests
for distributed SDMA compute+communication kernels.

Runs torch-free and GPU-free under both ``pytest`` and ``unittest``.
"""

from __future__ import annotations

import ctypes
import inspect
import unittest

from rocke import ModuleArtifact, compile_module, lower_kernel_to_llvm
from rocke.core.ir import BF16, I32, I64, IRBuilder
from rocke.core.ir_serialize import parse, serialize
from rocke.core.verify import verify, verify_or_raise
from rocke.dispatch.families.distributed import (
    BULK_REGISTERED,
    FUSED_REGISTERED,
    FUSED_RS_SHARDED,
    FUSED_SP_NORM,
    NATIVE_REGISTERED,
    NATIVE_TP_NORM,
    NATIVE_TP_SHARDED,
    PortfolioCache,
    compile_portfolio,
    default_gemm_allreduce_bindings,
    gemm_allreduce_graph,
    gemm_allreduce_rmsnorm_graph,
    optimize_distributed_graph,
    rewrite_allreduce_to_reducescatter,
)
from rocke.helpers.distributed import Local, Machine, Reduction, Tile
from rocke.helpers.fusion_ir import FusionOp, FusionTensor, build_graph
from rocke.instances import (
    AllGatherGemmSpec,
    DataSpec,
    DistGemmSpec,
    FoldEpilogueSpec,
    OrderedFoldSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_allgather_gemm,
    build_dist_gemm,
    build_gemm_allreduce,
    build_ordered_fold,
    build_transport,
    build_universal_gemm,
    select_allgather_gemm_spec,
    select_gemm_allreduce_spec,
)
from rocke.instances.common.distributed_sdma import (
    SUPPORTED_DISTRIBUTED_DTYPES,
)


class TestDistributedSdma(unittest.TestCase):
    def test_builder_signature_contract(self) -> None:
        """Every rocKE builder accepts exactly ``(spec, *, arch='gfx950')``."""
        builders = (
            build_dist_gemm,
            build_ordered_fold,
            build_transport,
            build_gemm_allreduce,
            build_allgather_gemm,
        )
        for fn in builders:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            self.assertEqual([p.name for p in params], ["spec", "arch"])
            self.assertEqual(params[0].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            self.assertEqual(params[1].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertEqual(params[1].default, "gfx950")

    def test_spec_defaults_require_only_problem_shape(self) -> None:
        """Primary specs can be constructed from problem shape alone."""
        dg = DistGemmSpec(m=2048, n=1024, k=512)
        self.assertEqual((dg.m, dg.n, dg.k), (2048, 1024, 512))
        of = OrderedFoldSpec(shard_elems=4096)
        self.assertEqual(of.shard_elems, 4096)
        fn = OrderedFoldSpec(
            shard_elems=512 * 4096,
            vec=8,
            wait_chunks=1,
            epilogue=FoldEpilogueSpec(kind="residual_rmsnorm", row_width=4096),
        )
        self.assertEqual(fn.grid, (512, 1, 1))
        ag = AllGatherGemmSpec(m=16384, n=1024, k=512)
        self.assertIsNotNone(ag.layout)
        self.assertEqual(ag.layout.total_bytes, 2 * 16384 * 512)

    def test_comm_ops_verify_and_roundtrip_portable_ir(self) -> None:
        """Transport-agnostic ``comm.*`` ops verify, round-trip, and lower identically."""
        b = IRBuilder("comm_roundtrip", capture_loc=False)
        ctx = b.param("ctx", I64)
        win = b.param("win", I64)
        peer = b.param("peer", I32)
        off = b.param("off", I64)
        q = b.param("q", I32)
        p_peer = b.comm_peer_ptr(win, peer, off, BF16)
        p_loc = b.comm_local_ptr(win, off, BF16)
        val = b.global_load(p_loc, b.const_i32(0), BF16)
        b.global_store(p_peer, b.const_i32(0), val, align=2, ordering="monotonic")
        b.comm_put(
            ctx, peer, win, off, win, off, b.const_i64(64), q, remote_signal=False
        )
        b.comm_put(
            ctx, peer, win, off, win, off, b.const_i64(64), q, remote_signal=True
        )
        b.comm_quiet(ctx, peer, q)
        b.comm_wait_signal(ctx, peer, q, b.const_i64(1))
        b.ret()

        verify_or_raise(b.kernel)
        ll_orig = lower_kernel_to_llvm(b.kernel, arch="gfx950", llvm_flavor="llvm24")
        rt = parse(serialize(b.kernel))
        verify_or_raise(rt)
        ll_rt = lower_kernel_to_llvm(rt, arch="gfx950", llvm_flavor="llvm24")
        self.assertEqual(ll_orig, ll_rt)

        # Negative validation checks
        with self.assertRaises(ValueError):
            b.comm_put(
                ctx, peer, win, off, win, off, b.const_i64(64), q, provider="bad"
            )
        with self.assertRaises(ValueError):
            b.comm_quiet(ctx, peer, q, provider="bad")
        with self.assertRaises(ValueError):
            b.comm_wait_signal(ctx, peer, q, b.const_i64(1), provider="bad")
        with self.assertRaises(TypeError):
            b.comm_local_ptr(win, peer, BF16)

        rt.body.ops[0].attrs["provider"] = "unknown_provider"
        self.assertTrue(any("unknown comm provider" in str(d) for d in verify(rt)))

    def test_distributed_modules_roundtrip_portable_ir(self) -> None:
        """Full distributed KernelModules round-trip through ir_serialize with identical LLVM IR."""
        specs_and_arches = [
            (
                build_gemm_allreduce(
                    select_gemm_allreduce_spec(
                        4096,
                        4096,
                        2048,
                        ranks=8,
                        dtype="bf16",
                        pipelined=True,
                        arch="gfx942",
                    ),
                    arch="gfx942",
                ),
                "gfx942",
            ),
            (
                build_gemm_allreduce(
                    select_gemm_allreduce_spec(
                        4096,
                        4096,
                        2048,
                        ranks=4,
                        dtype="bf16",
                        pipelined=True,
                        arch="gfx950",
                        gather_wire_dtype="fp8",
                    ),
                    arch="gfx950",
                ),
                "gfx950",
            ),
            (
                build_gemm_allreduce(
                    select_gemm_allreduce_spec(
                        4096,
                        4096,
                        2048,
                        ranks=4,
                        arch="gfx950",
                        collective="reduce_scatter",
                        fold_epilogue="residual_rmsnorm",
                    ),
                    arch="gfx950",
                ),
                "gfx950",
            ),
            (
                build_allgather_gemm(
                    select_allgather_gemm_spec(
                        16384, 1024, 512, ranks=8, arch="gfx950"
                    ),
                    arch="gfx950",
                ),
                "gfx950",
            ),
        ]
        for mod, arch in specs_and_arches:
            for kern in mod.kernels:
                verify_or_raise(kern)
                rt = parse(serialize(kern))
                verify_or_raise(rt)
                ll1 = lower_kernel_to_llvm(kern, arch=arch, llvm_flavor="llvm24")
                ll2 = lower_kernel_to_llvm(rt, arch=arch, llvm_flavor="llvm24")
                self.assertEqual(
                    ll1, ll2, f"portable IR round-trip drifted for {kern.name} ({arch})"
                )

    def test_universal_gemm_golden_neutral(self) -> None:
        spec = UniversalGemmSpec(
            name="neutral_gemm",
            tile=TileSpec(64, 64, 32, 2, 2, 1, 16, 16, 16),
            trait=TraitSpec(
                pipeline="compv4", scheduler="intrawave", epilogue="direct"
            ),
            data=DataSpec("bf16", "bf16", "bf16", "fp32"),
        )
        kern = build_universal_gemm(spec, arch="gfx950")
        verify_or_raise(kern)
        ll = lower_kernel_to_llvm(kern, arch="gfx950", llvm_flavor="llvm24")
        self.assertNotIn("store atomic bfloat", ll)
        self.assertNotIn("@cco_sdma_put_ptr", ll)

    def test_all_six_dtypes_and_both_cdna_arches(self) -> None:
        shapes = {
            "bf16": (2048, 1024, 512),
            "fp16": (2048, 1024, 512),
            "fp32": (1024, 1024, 256),
            "fp64": (2048, 2048, 512),
            "fp8": (1024, 1024, 512),
            "int8": (1024, 1024, 256),
        }
        for arch in ("gfx942", "gfx950"):
            for dtype in SUPPORTED_DISTRIBUTED_DTYPES:
                m, n, k = shapes[dtype]
                spec = select_gemm_allreduce_spec(
                    m, n, k, ranks=4, dtype=dtype, arch=arch
                )
                mod = build_gemm_allreduce(spec, arch=arch)
                self.assertEqual(len(mod.kernels), 7)
                for kern in mod.kernels:
                    verify_or_raise(kern)
                    ll = lower_kernel_to_llvm(kern, arch=arch, llvm_flavor="llvm24")
                    self.assertIn(f"define amdgpu_kernel void @{kern.name}", ll)

    def test_portfolio_general_shapes_dtypes_and_aliasing_guard(self) -> None:
        """compile_portfolio supports 2/4/8 ranks, general shapes/dtypes, and guards shared inputs."""
        # 1. 4-rank FP16 GEMM -> AllReduce at 4096x4096x2048 attaches a valid selected_spec
        nodes = (0, 0, 0, 0)
        machine = Machine(nodes, local_per_byte=0.25, net_start=1, net_per_byte=0.5)
        rule = Reduction({(0,): (((0, 1), 2), 3)}, {(0,): 0}, True, frozenset(range(4)))
        shape = (4096, 4096, 2048)
        g = gemm_allreduce_graph(shape, dtype="fp16")
        sizes, bindings = default_gemm_allreduce_bindings(
            shape, nodes, rule, dtype="fp16"
        )
        cache = PortfolioCache()
        compiled = compile_portfolio(
            g,
            sizes,
            {},
            machine,
            bindings=bindings,
            providers={
                "sdma_available": True,
                "uncached_window": True,
                "fingerprint": "cco-gfx950",
            },
            factories={
                NATIVE_REGISTERED: lambda: "native",
                BULK_REGISTERED: lambda: "bulk",
                FUSED_REGISTERED: lambda: "fused",
            },
            calibrate=lambda _c: {
                NATIVE_REGISTERED: 3.0,
                BULK_REGISTERED: 2.0,
                FUSED_REGISTERED: 1.0,
            },
            cache=cache,
            arch="gfx950",
        )
        self.assertEqual(compiled.chosen_backend, FUSED_REGISTERED)
        self.assertIsNone(compiled.fallback_reason)
        self.assertIsNotNone(compiled.selected_spec)
        self.assertEqual(compiled.selected_spec.gemm_fused.dtype, "fp16")
        self.assertEqual(compiled.selected_spec.gemm_fused.gemm.tile.warp_tile_k, 32)

        # 2. Shared auxiliary input R also observed in graph.outputs must NOT be rewritten
        g_shared_aux = build_graph(
            tensors=[
                FusionTensor("A", (4096, 2048), "bf16"),
                FusionTensor("B", (4096, 2048), "bf16"),
                FusionTensor("C", (4096, 4096), "bf16"),
                FusionTensor("Y", (4096, 4096), "bf16"),
                FusionTensor("R", (4096, 4096), "bf16"),
                FusionTensor("G", (4096,), "bf16"),
                FusionTensor("Z", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp(
                    "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_gemm"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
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
            outputs=("Z", "R"),
        )
        _rw, info = rewrite_allreduce_to_reducescatter(
            g_shared_aux, ranks=4, sharded_output=True
        )
        self.assertFalse(info["rewritten"])
        self.assertIn("shared", info["reason"])

        # 3. Private AllReduce -> Residual+RMSNorm rewrites & auto-builds SP KernelModule
        g_priv = gemm_allreduce_rmsnorm_graph(shape, public_ar=False)
        rw_ok, info_ok = rewrite_allreduce_to_reducescatter(
            g_priv, ranks=4, sharded_output=True
        )
        self.assertTrue(info_ok["rewritten"])
        self.assertEqual(rw_ok.tensors["Y"].shape, (1024, 4096))
        sp_sizes, sp_bindings = default_gemm_allreduce_bindings(shape, nodes, rule)
        for r in range(4):
            sp_sizes[Tile("R", r, (0,))] = shape[0] * shape[1] * 2
            sp_sizes[Tile("G", r, (0,))] = shape[1] * 2
        sp_bindings["residual_rmsnorm"] = Local(
            lambda _op, layouts: (
                (
                    Tile("Z", t.rank, t.key),
                    (t, Tile("R", t.rank, (0,)), Tile("G", t.rank, (0,))),
                    1024 * 4096 * 2,
                )
                for t in layouts["Y"]
            )
        )
        sp_compiled = compile_portfolio(
            g_priv,
            sp_sizes,
            {},
            machine,
            bindings=sp_bindings,
            providers={
                "sdma_available": True,
                "uncached_window": True,
                "fingerprint": "cco-gfx950",
            },
            factories={NATIVE_TP_NORM: lambda: "tp", FUSED_SP_NORM: lambda: "sp"},
            calibrate=lambda _c: {NATIVE_TP_NORM: 3.0, FUSED_SP_NORM: 1.0},
            allow_sp_rewrite=True,
            arch="gfx950",
        )
        self.assertEqual(sp_compiled.chosen_backend, FUSED_SP_NORM)
        self.assertEqual(sp_compiled.selected_spec.collective, "reduce_scatter")
        self.assertEqual(
            sp_compiled.selected_spec.fold.epilogue.kind, "residual_rmsnorm"
        )
        sp_mod = sp_compiled.build_module()
        self.assertIsNotNone(sp_mod)
        self.assertEqual(len(sp_mod.kernels), 4)
        for kern in sp_mod.kernels:
            verify_or_raise(kern)

    def test_general_super_fusion_and_multi_collective_optimizer(self) -> None:
        """Any eligible post-AllReduce pointwise/norm chain auto-super-fuses into OrderedFold."""
        nodes = (0, 0, 0, 0)
        machine = Machine(nodes, local_per_byte=0.25, net_start=1, net_per_byte=0.5)
        rule = Reduction({(0,): (((0, 1), 2), 3)}, {(0,): 0}, True, frozenset(range(4)))
        shape = (4096, 4096, 2048)

        # 1. Multi-collective graph: two AllReduces (one private+rowwise, one public)
        g_multi = build_graph(
            tensors=[
                FusionTensor("A1", (4096, 2048), "bf16"),
                FusionTensor("B1", (4096, 2048), "bf16"),
                FusionTensor("C1", (4096, 4096), "bf16"),
                FusionTensor("Y1", (4096, 4096), "bf16"),
                FusionTensor("Z1", (4096, 4096), "bf16"),
                FusionTensor("C2", (4096, 4096), "bf16"),
                FusionTensor("Y2", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp(
                    "g1", "rocke_kernel", ("A1", "B1"), ("C1",), {"kernel": "bf16_gemm"}
                ),
                FusionOp("ar1", "all_reduce", ("C1",), ("Y1",), {}),
                FusionOp("act1", "rocke_kernel", ("Y1",), ("Z1",), {"kernel": "silu"}),
                FusionOp("ar2", "all_reduce", ("C2",), ("Y2",), {}),
            ],
            inputs=("A1", "B1", "C2"),
            outputs=("Z1", "Y2"),
        )
        opt_multi, info_multi = optimize_distributed_graph(
            g_multi, ranks=4, allow_sharded_output=True
        )
        self.assertTrue(info_multi["rewritten"])
        self.assertEqual(opt_multi.ops["ar1"].kind, "reduce_scatter")
        self.assertEqual(opt_multi.ops["ar2"].kind, "all_reduce")
        self.assertEqual(opt_multi.tensors["Z1"].shape, (1024, 4096))
        self.assertEqual(opt_multi.tensors["Y2"].shape, (4096, 4096))

        # 2. Adjacent private ReduceScatter -> AllGather collapses and then re-shards with consumer
        g_rs_ag = build_graph(
            tensors=[
                FusionTensor("C", (4096, 4096), "bf16"),
                FusionTensor("S", (1024, 4096), "bf16"),
                FusionTensor("Y", (4096, 4096), "bf16"),
                FusionTensor("Z", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp("rs", "reduce_scatter", ("C",), ("S",), {}),
                FusionOp("ag", "all_gather", ("S",), ("Y",), {}),
                FusionOp("act", "rocke_kernel", ("Y",), ("Z",), {"kernel": "gelu"}),
            ],
            inputs=("C",),
            outputs=("Z",),
        )
        from rocke.helpers.distributed import Exchange, Tile

        # Without an explicit key-preserving Exchange contract, default gather
        # prefixes keys with source rank, so RS -> AG must NOT collapse.
        opt_no_c, info_no_c = optimize_distributed_graph(
            g_rs_ag, ranks=4, allow_sharded_output=True
        )
        self.assertFalse(info_no_c["rewritten"])
        self.assertEqual(
            [op.kind for op in opt_no_c.topological_ops()],
            ["reduce_scatter", "all_gather", "rocke_kernel"],
        )

        # With an explicit key-preserving Exchange contract, RS -> AG collapses
        # into all_reduce (and respects custom contracts without re-sharding).
        rs_rule_kp = Reduction(
            {(i,): (((0, 1), 2), 3) for i in range(4)},
            {(i,): i for i in range(4)},
            False,
        )
        ag_kp = Exchange(
            {
                Tile("S", owner, key): [(dst, key) for dst in range(4)]
                for key, owner in rs_rule_kp.owners.items()
            }
        )
        opt_rs_ag, info_rs_ag = optimize_distributed_graph(
            g_rs_ag,
            ranks=4,
            allow_sharded_output=True,
            contracts={"rs": rs_rule_kp, "ag": ag_kp},
        )
        self.assertTrue(info_rs_ag["rewritten"])
        self.assertEqual(
            [op.kind for op in opt_rs_ag.topological_ops()],
            ["all_reduce", "rocke_kernel"],
        )
        self.assertEqual(opt_rs_ag.tensors["Z"].shape, (4096, 4096))

        # 3. Arbitrary 5-op chain (GEMM -> AR -> BiasAdd -> SiLU -> ResidualAdd) auto-super-fuses!
        g_pw = build_graph(
            tensors=[
                FusionTensor("A", (4096, 2048), "bf16"),
                FusionTensor("B", (4096, 2048), "bf16"),
                FusionTensor("C", (4096, 4096), "bf16"),
                FusionTensor("Y", (4096, 4096), "bf16"),
                FusionTensor("bias", (4096,), "bf16"),
                FusionTensor("T1", (4096, 4096), "bf16"),
                FusionTensor("T2", (4096, 4096), "bf16"),
                FusionTensor("res", (4096, 4096), "bf16"),
                FusionTensor("Z", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp(
                    "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_gemm"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
                ),
                FusionOp(
                    "badd",
                    "rocke_kernel",
                    ("Y", "bias"),
                    ("T1",),
                    {"kernel": "bias_add"},
                ),
                FusionOp("act", "rocke_kernel", ("T1",), ("T2",), {"kernel": "silu"}),
                FusionOp(
                    "radd",
                    "rocke_kernel",
                    ("T2", "res"),
                    ("Z",),
                    {"kernel": "residual_add"},
                ),
            ],
            inputs=("A", "B", "bias", "res"),
            outputs=("Z",),
        )
        sizes, bindings = default_gemm_allreduce_bindings(shape, nodes, rule)
        for r in range(4):
            sizes[Tile("bias", r, (0,))] = 4096 * 2
            sizes[Tile("res", r, (0,))] = 4096 * 4096 * 2
        bindings.update(
            {
                "bias_add": Local(
                    lambda _o, l: (
                        (
                            Tile("T1", t.rank, t.key),
                            (t, Tile("bias", t.rank, (0,))),
                            1024 * 4096 * 2,
                        )
                        for t in l["Y"]
                    )
                ),
                "silu": Local(
                    lambda _o, l: (
                        (Tile("T2", t.rank, t.key), (t,), 1024 * 4096 * 2)
                        for t in l["T1"]
                    )
                ),
                "residual_add": Local(
                    lambda _o, l: (
                        (
                            Tile("Z", t.rank, t.key),
                            (t, Tile("res", t.rank, (0,))),
                            1024 * 4096 * 2,
                        )
                        for t in l["T2"]
                    )
                ),
            }
        )
        c_pw = compile_portfolio(
            g_pw,
            sizes,
            {},
            machine,
            bindings=bindings,
            providers={
                "sdma_available": True,
                "uncached_window": True,
                "fingerprint": "cco-gfx950",
            },
            factories={NATIVE_TP_SHARDED: lambda: "tp", FUSED_RS_SHARDED: lambda: "sp"},
            calibrate=lambda _c: {NATIVE_TP_SHARDED: 3.0, FUSED_RS_SHARDED: 1.0},
            allow_sp_rewrite=True,
            arch="gfx950",
        )
        self.assertTrue(c_pw.spec_summary["super_fused"])
        self.assertEqual(c_pw.selected_spec.collective, "reduce_scatter")
        self.assertEqual(c_pw.selected_spec.fold.epilogue.kind, "pointwise")
        self.assertEqual(len(c_pw.selected_spec.fold.epilogue.ops), 3)
        pw_mod = c_pw.build_module()
        self.assertIsNotNone(pw_mod)
        for kern in pw_mod.kernels:
            verify_or_raise(kern)
            rt = parse(serialize(kern))
            verify_or_raise(rt)
            self.assertEqual(
                lower_kernel_to_llvm(kern, arch="gfx950", llvm_flavor="llvm24"),
                lower_kernel_to_llvm(rt, arch="gfx950", llvm_flavor="llvm24"),
            )

        # 4. BiasAdd -> ResidualAdd -> LayerNorm auto-super-fuses into 1-WG-per-row LayerNorm fold!
        g_ln = build_graph(
            tensors=[
                FusionTensor("A", (4096, 2048), "bf16"),
                FusionTensor("B", (4096, 2048), "bf16"),
                FusionTensor("C", (4096, 4096), "bf16"),
                FusionTensor("Y", (4096, 4096), "bf16"),
                FusionTensor("bias", (4096,), "bf16"),
                FusionTensor("T1", (4096, 4096), "bf16"),
                FusionTensor("res", (4096, 4096), "bf16"),
                FusionTensor("T2", (4096, 4096), "bf16"),
                FusionTensor("G", (4096,), "bf16"),
                FusionTensor("beta", (4096,), "bf16"),
                FusionTensor("Z", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp(
                    "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_gemm"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
                ),
                FusionOp(
                    "badd",
                    "rocke_kernel",
                    ("Y", "bias"),
                    ("T1",),
                    {"kernel": "bias_add"},
                ),
                FusionOp(
                    "radd",
                    "rocke_kernel",
                    ("T1", "res"),
                    ("T2",),
                    {"kernel": "residual_add"},
                ),
                FusionOp(
                    "ln",
                    "rocke_kernel",
                    ("T2", "G", "beta"),
                    ("Z",),
                    {"kernel": "layernorm", "eps": 1e-5},
                ),
            ],
            inputs=("A", "B", "bias", "res", "G", "beta"),
            outputs=("Z",),
        )
        ln_sizes = dict(sizes)
        for r in range(4):
            ln_sizes[Tile("G", r, (0,))] = 4096 * 2
            ln_sizes[Tile("beta", r, (0,))] = 4096 * 2
        ln_bindings = dict(bindings)
        ln_bindings["residual_add"] = Local(
            lambda _o, l: (
                (
                    Tile("T2", t.rank, t.key),
                    (t, Tile("res", t.rank, (0,))),
                    1024 * 4096 * 2,
                )
                for t in l["T1"]
            )
        )
        ln_bindings["layernorm"] = Local(
            lambda _o, l: (
                (
                    Tile("Z", t.rank, t.key),
                    (t, Tile("G", t.rank, (0,)), Tile("beta", t.rank, (0,))),
                    1024 * 4096 * 2,
                )
                for t in l["T2"]
            )
        )
        c_ln = compile_portfolio(
            g_ln,
            ln_sizes,
            {},
            machine,
            bindings=ln_bindings,
            providers={
                "sdma_available": True,
                "uncached_window": True,
                "fingerprint": "cco-gfx950",
            },
            factories={NATIVE_TP_SHARDED: lambda: "tp", FUSED_RS_SHARDED: lambda: "sp"},
            calibrate=lambda _c: {NATIVE_TP_SHARDED: 3.0, FUSED_RS_SHARDED: 1.0},
            allow_sp_rewrite=True,
            arch="gfx950",
        )
        self.assertTrue(c_ln.spec_summary["super_fused"])
        self.assertEqual(c_ln.selected_spec.fold.epilogue.kind, "layernorm")
        self.assertEqual(len(c_ln.selected_spec.fold.epilogue.ops), 2)
        ln_mod = c_ln.build_module()
        self.assertIsNotNone(ln_mod)
        for kern in ln_mod.kernels:
            verify_or_raise(kern)
            rt = parse(serialize(kern))
            verify_or_raise(rt)
            self.assertEqual(
                lower_kernel_to_llvm(kern, arch="gfx950", llvm_flavor="llvm24"),
                lower_kernel_to_llvm(rt, arch="gfx950", llvm_flavor="llvm24"),
            )

        # 5. Opaque sharding-invariant op still rewrites AR -> RS cleanly without register super-fusion
        g_opaque = build_graph(
            tensors=[
                FusionTensor("A", (4096, 2048), "bf16"),
                FusionTensor("B", (4096, 2048), "bf16"),
                FusionTensor("C", (4096, 4096), "bf16"),
                FusionTensor("Y", (4096, 4096), "bf16"),
                FusionTensor("Z", (4096, 4096), "bf16"),
            ],
            ops=[
                FusionOp(
                    "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_gemm"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
                ),
                FusionOp(
                    "custom",
                    "rocke_kernel",
                    ("Y",),
                    ("Z",),
                    {"kernel": "custom_op", "sharding_invariant": True},
                ),
            ],
            inputs=("A", "B"),
            outputs=("Z",),
        )
        op_bindings = dict(bindings)
        op_bindings["custom_op"] = Local(
            lambda _o, l: (
                (Tile("Z", t.rank, t.key), (t,), 1024 * 4096 * 2) for t in l["Y"]
            )
        )
        op_sizes = {k: v for k, v in sizes.items() if k.tensor in ("A", "B")}
        c_op = compile_portfolio(
            g_opaque,
            op_sizes,
            {},
            machine,
            bindings=op_bindings,
            providers={
                "sdma_available": True,
                "uncached_window": True,
                "fingerprint": "cco-gfx950",
            },
            factories={NATIVE_TP_SHARDED: lambda: "tp", FUSED_RS_SHARDED: lambda: "sp"},
            calibrate=lambda _c: {NATIVE_TP_SHARDED: 3.0, FUSED_RS_SHARDED: 1.0},
            allow_sp_rewrite=True,
            arch="gfx950",
        )
        self.assertTrue(c_op.spec_summary["rewrite"]["rewritten"])
        self.assertFalse(c_op.spec_summary["super_fused"])
        self.assertEqual(c_op.selected_spec.fold.epilogue.kind, "none")

    def test_comgr_device_bitcode_linking_stub(self) -> None:
        from rocke.runtime import comgr as comgr_impl
        from rocke.tests.lanes import BUILD_VARIANT, skip_until

        try:
            comgr_impl._resolve_lib()
        except comgr_impl.ComgrError as exc:
            skip_until(BUILD_VARIANT, reason=f"COMGR not loadable: {str(exc)[:120]}")

        stub_ir = (
            'target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-'
            "p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-"
            "i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-"
            'v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"\n'
            'target triple = "amdgcn-amd-amdhsa"\n'
            "define i64 @cco_lsa_ptr(i64 %w, i32 %p, i64 %o) { ret i64 %o }\n"
            "define i64 @cco_local_ptr(i64 %w, i64 %o) { ret i64 %o }\n"
            "define i32 @cco_sdma_put_ptr__thread(i64 %dc, i32 %p, i64 %d, i64 %s, i64 %n, i32 %q, i32 %f) { ret i32 0 }\n"
            "define i32 @cco_sdma_put_ptr_rsig__thread(i64 %dc, i32 %p, i64 %d, i64 %s, i64 %n, i32 %q) { ret i32 0 }\n"
            "define i32 @cco_sdma_quiet_queue(i64 %dc, i32 %p, i32 %q) { ret i32 0 }\n"
            "define i32 @cco_sdma_wait_signal(i64 %dc, i32 %p, i32 %q, i64 %e) { ret i32 0 }\n"
        )
        lib = comgr_impl._resolve_lib()
        isa = b"amdgcn-amd-amdhsa--gfx950"
        src = comgr_impl._Data()
        src_set = comgr_impl._DataSet()
        bc_set = comgr_impl._DataSet()
        info = comgr_impl._ActionInfo()
        comgr_impl._check(
            lib.amd_comgr_create_data(
                comgr_impl.AMD_COMGR_DATA_KIND_SOURCE, ctypes.byref(src)
            ),
            "create_data",
        )
        raw = stub_ir.encode("utf-8")
        comgr_impl._check(lib.amd_comgr_set_data(src, len(raw), raw), "set_data")
        comgr_impl._check(
            lib.amd_comgr_set_data_name(src, b"comm_stub.ll"), "set_data_name"
        )
        comgr_impl._check(
            lib.amd_comgr_create_data_set(ctypes.byref(src_set)), "create_src_set"
        )
        comgr_impl._check(lib.amd_comgr_data_set_add(src_set, src), "add_src")
        comgr_impl._check(
            lib.amd_comgr_create_data_set(ctypes.byref(bc_set)), "create_bc_set"
        )
        comgr_impl._check(
            lib.amd_comgr_create_action_info(ctypes.byref(info)), "create_info"
        )
        comgr_impl._check(
            lib.amd_comgr_action_info_set_language(
                info, comgr_impl.AMD_COMGR_LANGUAGE_LLVM_IR
            ),
            "set_lang",
        )
        comgr_impl._check(lib.amd_comgr_action_info_set_isa_name(info, isa), "set_isa")
        comgr_impl._check(
            lib.amd_comgr_do_action(
                comgr_impl.AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC, info, src_set, bc_set
            ),
            "compile_stub_bc",
        )
        bc_bytes = comgr_impl._extract_first(bc_set, comgr_impl.AMD_COMGR_DATA_KIND_BC)
        comgr_impl._destroy_action_info(info)
        comgr_impl._destroy_data_set(bc_set)
        comgr_impl._destroy_data_set(src_set)
        comgr_impl._release_data(src)

        spec = select_gemm_allreduce_spec(
            2048, 1024, 512, ranks=4, dtype="bf16", pipelined=True, arch="gfx950"
        )
        mod = build_gemm_allreduce(spec, arch="gfx950")
        art = compile_module(
            mod,
            arch="gfx950",
            device_bitcode=(bc_bytes,),
            capture_ir_text=False,
            backend="python",
        )
        self.assertIsInstance(art, ModuleArtifact)
        self.assertTrue(art.hsaco.startswith(b"\x7fELF"))
        self.assertGreater(len(art.hsaco), 4096)

    def test_selector_default_arch_is_gfx950(self) -> None:
        """All selectors follow rocKE's default arch='gfx950' rule."""
        for fn in (select_gemm_allreduce_spec, select_allgather_gemm_spec):
            sig = inspect.signature(fn)
            self.assertEqual(sig.parameters["arch"].default, "gfx950")

    def test_select_accepts_rocke_fused_epilogue_directly(self) -> None:
        """select_gemm_allreduce_spec accepts rocke.helpers.fuse.FusedEpilogue directly."""
        from rocke.helpers.fuse import BiasAdd, FusedEpilogue, ResidualAdd, SiLU

        ops = (
            BiasAdd(param_name="bias", dtype="bf16"),
            SiLU(dtype="bf16"),
            ResidualAdd(param_name="res", dtype="bf16"),
        )
        spec_fe = select_gemm_allreduce_spec(
            4096,
            4096,
            2048,
            ranks=4,
            collective="reduce_scatter",
            fold_epilogue=FusedEpilogue(ops=ops),
            arch="gfx950",
        )
        spec_ep = select_gemm_allreduce_spec(
            4096,
            4096,
            2048,
            ranks=4,
            collective="reduce_scatter",
            fold_epilogue=FoldEpilogueSpec(kind="pointwise", row_width=4096, ops=ops),
            arch="gfx950",
        )
        self.assertEqual(spec_fe.fold.epilogue, spec_ep.fold.epilogue)
        ll_fe = lower_kernel_to_llvm(
            build_ordered_fold(spec_fe.fold, arch="gfx950"),
            arch="gfx950",
            llvm_flavor="llvm24",
        )
        ll_ep = lower_kernel_to_llvm(
            build_ordered_fold(spec_ep.fold, arch="gfx950"),
            arch="gfx950",
            llvm_flavor="llvm24",
        )
        self.assertEqual(ll_fe, ll_ep)

    def test_selectors_reject_unsupported_arches_upfront(self) -> None:
        """Selectors fail fast on any target outside SUPPORTED_SDMA_ARCHES."""
        for bad_arch in ("gfx90a", "gfx1151", "gfx1201"):
            with self.assertRaisesRegex(ValueError, "unsupported target arch"):
                select_gemm_allreduce_spec(2048, 1024, 512, ranks=4, arch=bad_arch)
            with self.assertRaisesRegex(ValueError, "unsupported target arch"):
                select_allgather_gemm_spec(4096, 1024, 512, ranks=4, arch=bad_arch)

    def test_unsupported_comm_hook_paths_raise(self) -> None:
        """Unsupported UniversalGemmSpec combinations with _comm_hook are explicitly guarded."""
        from rocke.instances.common.distributed_sdma import SdmaProducerHook

        hook = SdmaProducerHook(
            ranks=4,
            rows_per_owner=1,
            chunks_per_owner=1,
            tiles_per_chunk=1,
            m_tiles=4,
            input_off=0,
            recv_off=1024,
            slice_bytes=1024,
            write_through=True,
        )
        base_tile = TileSpec(64, 64, 16, 2, 2, 1, 16, 16, 16)
        base_data = DataSpec("bf16", "bf16", "bf16", "fp32")

        # chiplet_swizzle=True + _comm_hook
        swz_spec = UniversalGemmSpec(
            name="guard_swz",
            tile=base_tile,
            trait=TraitSpec(
                pipeline="compv4",
                scheduler="intrawave",
                epilogue="direct",
                chiplet_swizzle=True,
            ),
            data=base_data,
        )
        object.__setattr__(swz_spec, "_comm_hook", hook)
        with self.assertRaisesRegex(ValueError, "chiplet_swizzle"):
            build_universal_gemm(swz_spec, arch="gfx950")

        # batched=True + _comm_hook
        batched_spec = UniversalGemmSpec(
            name="guard_batched",
            batched=True,
            tile=base_tile,
            trait=TraitSpec(
                pipeline="compv4", scheduler="intrawave", epilogue="direct"
            ),
            data=base_data,
        )
        object.__setattr__(batched_spec, "_comm_hook", hook)
        with self.assertRaisesRegex(ValueError, "batched"):
            build_universal_gemm(batched_spec, arch="gfx950")

        # epilogue="cshuffle" + store_ordering
        cshuffle_spec = UniversalGemmSpec(
            name="guard_cshuffle",
            tile=base_tile,
            trait=TraitSpec(
                pipeline="compv4", scheduler="intrawave", epilogue="cshuffle"
            ),
            data=base_data,
        )
        object.__setattr__(cshuffle_spec, "_comm_hook", hook)
        with self.assertRaisesRegex(ValueError, "cshuffle"):
            build_universal_gemm(cshuffle_spec, arch="gfx950")

    def test_dispatcher_registry_and_sweep_surface(self) -> None:
        """DISTRIBUTED_REGISTRY exposes auto dispatch, opt_in sweep, and capability checks."""
        from rocke.dispatch import (
            DistributedRequest,
            dispatch_distributed,
            dispatch_distributed_all,
            distributed_sweep_space,
            registered_distributed_combos,
        )

        req_ar = DistributedRequest(
            m=4096,
            n=4096,
            k=2048,
            ranks=4,
            arch="gfx950",
            collective="all_reduce",
            dtype="bf16",
        )
        res = dispatch_distributed(req_ar)
        self.assertEqual(res.candidate.algorithm, "all_reduce_pipelined")
        self.assertFalse(res.candidate.opt_in)

        all_res = dispatch_distributed_all(req_ar)
        algos = {r.candidate.algorithm for r in all_res}
        self.assertEqual(
            algos,
            {"all_reduce_pipelined", "all_reduce_bulk", "all_reduce_fp8_gather"},
        )
        self.assertEqual(len(registered_distributed_combos(req_ar)), 3)
        self.assertEqual(len(distributed_sweep_space(req_ar)), 3)

        # ReduceScatter and AllGather->GEMM requests route to their registered candidates
        req_rs = DistributedRequest(
            m=4096,
            n=4096,
            k=2048,
            ranks=4,
            arch="gfx950",
            collective="reduce_scatter",
            dtype="bf16",
            fold_epilogue="residual_rmsnorm",
        )
        res_rs = dispatch_distributed(req_rs)
        self.assertEqual(res_rs.candidate.algorithm, "reduce_scatter_pipelined")

        req_ag = DistributedRequest(
            m=16384,
            n=1024,
            k=512,
            ranks=4,
            arch="gfx950",
            collective="all_gather_gemm",
            dtype="bf16",
        )
        res_ag = dispatch_distributed(req_ag)
        self.assertEqual(res_ag.candidate.algorithm, "all_gather_gemm_pipelined")

        # Unsupported arch returns empty sweep
        req_bad = DistributedRequest(m=256, n=256, k=128, ranks=4, arch="gfx1151")
        self.assertEqual(dispatch_distributed_all(req_bad), ())

    def test_representative_ir_golden_all_flavors(self) -> None:
        """All 31 representative distributed kernels match committed IR SHA-256 across llvm20/22/23/24."""
        import hashlib
        import json
        from pathlib import Path

        from rocke.helpers.fuse import BiasAdd, ResidualAdd, SiLU

        golden_path = (
            Path(__file__).resolve().parents[1]
            / "golden"
            / "distributed_sdma_ir_sha256.json"
        )
        expected = json.loads(golden_path.read_text())

        spec_32m = select_gemm_allreduce_spec(
            4096, 4096, 2048, ranks=8, dtype="bf16", arch="gfx942"
        )
        mod_32m = build_gemm_allreduce(spec_32m, arch="gfx942")
        spec_4m_fp16 = select_gemm_allreduce_spec(
            2048, 1024, 512, ranks=8, dtype="fp16", arch="gfx942"
        )
        fused_fp16 = build_dist_gemm(spec_4m_fp16.gemm_fused, arch="gfx942")
        fold_fp16 = build_ordered_fold(spec_4m_fp16.fold, arch="gfx942")
        spec_128m_rsig = select_gemm_allreduce_spec(
            8192, 8192, 2048, ranks=8, dtype="bf16", pipelined=True, arch="gfx942"
        )
        mod_128m_rsig = build_gemm_allreduce(spec_128m_rsig, arch="gfx942")
        sp_mod = build_gemm_allreduce(
            select_gemm_allreduce_spec(
                8192,
                8192,
                2048,
                ranks=8,
                collective="reduce_scatter",
                fold_epilogue="residual_rmsnorm",
                arch="gfx942",
            ),
            arch="gfx942",
        )
        ag_mod = build_allgather_gemm(
            select_allgather_gemm_spec(16384, 1024, 512, ranks=8, arch="gfx942"),
            arch="gfx942",
        )
        mod_950_rsig = build_gemm_allreduce(
            select_gemm_allreduce_spec(
                8192, 8192, 2048, ranks=4, dtype="bf16", pipelined=True, arch="gfx950"
            ),
            arch="gfx950",
        )
        mod_950_fp8g = build_gemm_allreduce(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=4,
                dtype="bf16",
                pipelined=True,
                arch="gfx950",
                gather_wire_dtype="fp8",
            ),
            arch="gfx950",
        )
        sp_mod_950 = build_gemm_allreduce(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=4,
                collective="reduce_scatter",
                fold_epilogue="residual_rmsnorm",
                arch="gfx950",
            ),
            arch="gfx950",
        )
        ag_mod_950 = build_allgather_gemm(
            select_allgather_gemm_spec(16384, 1024, 512, ranks=4, arch="gfx950"),
            arch="gfx950",
        )
        fp32_fused = build_dist_gemm(
            select_gemm_allreduce_spec(
                1024, 1024, 256, ranks=8, dtype="fp32", arch="gfx942"
            ).gemm_fused,
            arch="gfx942",
        )
        fp64_fused = build_dist_gemm(
            select_gemm_allreduce_spec(
                2048, 2048, 512, ranks=8, dtype="fp64", arch="gfx942"
            ).gemm_fused,
            arch="gfx942",
        )
        fp8_fused = build_dist_gemm(
            select_gemm_allreduce_spec(
                1024, 1024, 512, ranks=8, dtype="fp8", arch="gfx942"
            ).gemm_fused,
            arch="gfx942",
        )
        int8_fused = build_dist_gemm(
            select_gemm_allreduce_spec(
                1024, 1024, 256, ranks=8, dtype="int8", arch="gfx942"
            ).gemm_fused,
            arch="gfx942",
        )
        pw_ep = FoldEpilogueSpec(
            kind="pointwise",
            row_width=4096,
            ops=(
                BiasAdd(param_name="bias", dtype="bf16"),
                SiLU(dtype="bf16"),
                ResidualAdd(param_name="res", dtype="bf16"),
            ),
        )
        ln_ep = FoldEpilogueSpec(
            kind="layernorm",
            row_width=4096,
            eps=1e-5,
            ops=(
                BiasAdd(param_name="bias", dtype="bf16"),
                ResidualAdd(param_name="res", dtype="bf16"),
            ),
        )
        pw_fold_942 = build_ordered_fold(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=8,
                collective="reduce_scatter",
                fold_epilogue=pw_ep,
                arch="gfx942",
            ).fold,
            arch="gfx942",
        )
        ln_fold_942 = build_ordered_fold(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=8,
                collective="reduce_scatter",
                fold_epilogue=ln_ep,
                arch="gfx942",
            ).fold,
            arch="gfx942",
        )
        pw_fold_950 = build_ordered_fold(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=4,
                collective="reduce_scatter",
                fold_epilogue=pw_ep,
                arch="gfx950",
            ).fold,
            arch="gfx950",
        )
        ln_fold_950 = build_ordered_fold(
            select_gemm_allreduce_spec(
                4096,
                4096,
                2048,
                ranks=4,
                collective="reduce_scatter",
                fold_epilogue=ln_ep,
                arch="gfx950",
            ).fold,
            arch="gfx950",
        )

        kernels = [
            ("bf16_32m_fused_gemm", mod_32m.primary, "gfx942"),
            ("bf16_32m_plain_gemm", mod_32m.companions["plain_gemm"], "gfx942"),
            ("bf16_32m_ordered_fold", mod_32m.companions["fold"], "gfx942"),
            ("sdma_scatter", mod_32m.companions["scatter"], "gfx942"),
            ("sdma_drain", mod_32m.companions["drain"], "gfx942"),
            ("sdma_gather", mod_32m.companions["gather"], "gfx942"),
            ("sdma_rs_barrier", mod_32m.companions["rs_barrier"], "gfx942"),
            ("fp16_4m_fused_gemm", fused_fp16, "gfx942"),
            ("fp16_4m_ordered_fold", fold_fp16, "gfx942"),
            ("bf16_128m_rsig_fused_gemm", mod_128m_rsig.primary, "gfx942"),
            ("bf16_128m_rsig_fold", mod_128m_rsig.companions["fold"], "gfx942"),
            ("bf16_128m_rsig_gather", mod_128m_rsig.companions["gather"], "gfx942"),
            ("sp_fold_res_rmsnorm", sp_mod.companions["fold"], "gfx942"),
            ("ag_pipelined_gemm", ag_mod.primary, "gfx942"),
            ("ag_push_rsig", ag_mod.companions["ag_push"], "gfx942"),
            ("ag_seq_gather", ag_mod.companions["seq_gather"], "gfx942"),
            ("ag_seq_ack", ag_mod.companions["seq_ack"], "gfx942"),
            ("gfx950_bf16_128m_rsig_fused_gemm", mod_950_rsig.primary, "gfx950"),
            ("gfx950_bf16_fp8g_fold_quant", mod_950_fp8g.companions["fold"], "gfx950"),
            ("gfx950_bf16_fp8g_gather", mod_950_fp8g.companions["gather"], "gfx950"),
            ("gfx950_bf16_fp8g_dequant", mod_950_fp8g.companions["dequant"], "gfx950"),
            ("gfx950_sp_fold_res_rmsnorm", sp_mod_950.companions["fold"], "gfx950"),
            ("gfx950_ag_pipelined_gemm", ag_mod_950.primary, "gfx950"),
            ("fp32_fused_gemm", fp32_fused, "gfx942"),
            ("fp64_fused_gemm", fp64_fused, "gfx942"),
            ("fp8_fused_gemm", fp8_fused, "gfx942"),
            ("int8_fused_gemm", int8_fused, "gfx942"),
            ("sp_fold_pointwise_bias_silu_res", pw_fold_942, "gfx942"),
            ("sp_fold_layernorm_bias_res", ln_fold_942, "gfx942"),
            ("gfx950_sp_fold_pointwise_bias_silu_res", pw_fold_950, "gfx950"),
            ("gfx950_sp_fold_layernorm_bias_res", ln_fold_950, "gfx950"),
        ]

        for flavor in ("llvm20", "llvm22", "llvm23", "llvm24"):
            actual = {}
            for name, kern, arch in kernels:
                ll = lower_kernel_to_llvm(kern, arch=arch, llvm_flavor=flavor)
                actual[name] = hashlib.sha256(ll.encode("utf-8")).hexdigest()
            self.assertEqual(
                actual, expected[flavor], f"IR golden mismatch on {flavor}"
            )

    def test_row_norm_requires_reduce_scatter_and_respects_signal_stride(self) -> None:
        """Row-norm fold epilogues require reduce_scatter and honor signal_stride."""
        for norm_kind in ("residual_rmsnorm", "rmsnorm", "layernorm"):
            with self.assertRaises(ValueError):
                select_gemm_allreduce_spec(
                    4096,
                    4096,
                    2048,
                    ranks=8,
                    collective="all_reduce",
                    fold_epilogue=norm_kind,
                    arch="gfx942",
                )
        sp_spec = select_gemm_allreduce_spec(
            4096,
            4096,
            2048,
            ranks=8,
            collective="reduce_scatter",
            fold_epilogue="residual_rmsnorm",
            arch="gfx942",
        )
        ll_default = lower_kernel_to_llvm(
            build_ordered_fold(sp_spec.fold, arch="gfx942"),
            arch="gfx942",
            llvm_flavor="llvm24",
        )
        self.assertNotIn("mul nsw i64", ll_default)
        self.assertIn("add nuw i64", ll_default)
        self.assertIn("%sig_cursor", ll_default)

    def test_global_store_ordering_alignment_and_scalar_checks(self) -> None:
        """Ordered global_store enforces scalar power-of-2 type and natural alignment."""
        from rocke.core.ir import F32, IRBuilder, Op, PtrType
        from rocke.core.verify import verify

        b = IRBuilder("bad_align", capture_loc=False)
        ptr = b.param("p", PtrType(F32, "global"))
        val = b.const_f32(1.0)
        with self.assertRaises(ValueError):
            b.global_store(ptr, b.const_i32(0), val, align=1, ordering="monotonic")
        vec = b.vec_pack([val, val], F32)
        with self.assertRaises(ValueError):
            b.global_store(ptr, b.const_i32(0), vec, align=8, ordering="monotonic")

        # Also verify core/verify.py catches malformed IR directly.
        bv = IRBuilder("direct_op_check", capture_loc=False)
        p_v = bv.param("p", PtrType(F32, "global"))
        idx_v = bv.const_i32(0)
        val_v = bv.const_f32(1.0)
        bv.kernel.body.ops.append(
            Op(
                "memref.global_store_typed",
                [p_v, idx_v, val_v],
                [],
                {"elem_type": "f32", "align": 2, "ordering": "monotonic"},
            )
        )
        bv.ret()
        errs = verify(bv.kernel)
        self.assertTrue(
            any("align >= 4" in str(e) for e in errs),
            f"expected alignment error from verify(), got {errs}",
        )

    def test_sdma_helpers_pow2_and_comm_hook_guards(self) -> None:
        """Reject non-pow2 chunk schedules and unsupported _comm_hook kernel traits."""
        from rocke.core.ir import I32, I64, IRBuilder, PtrType
        from rocke.instances.common._distributed_sdma_helpers import (
            AllGatherConsumerHook,
            SdmaProducerHook,
            emit_sdma_completion_epilogue,
        )
        from rocke.instances.common.block_scale_gemm import (
            BlockScaleGemmSpec,
            build_block_scale_gemm,
        )
        from rocke.instances.common.gemm_universal import (
            TileSpec,
            TraitSpec,
            UniversalGemmSpec,
            build_universal_gemm,
        )

        b = IRBuilder("bad_tpc", capture_loc=False)
        with self.assertRaises(ValueError):
            emit_sdma_completion_epilogue(
                b,
                dev_comm=b.param("dc", I64),
                window=b.param("w", I64),
                counts=b.param("c", PtrType(I32, "global")),
                rank_val=b.param("r", I32),
                enabled=b.param("e", I32),
                ranks=8,
                rows_per_owner=4,
                chunks_per_owner=2,
                tiles_per_chunk=3,
                m_tiles=32,
                input_off=4096,
                recv_off=8192,
                slice_bytes=4096,
                counter_stride=32,
            )

        hook = SdmaProducerHook(
            ranks=8,
            rows_per_owner=4,
            chunks_per_owner=1,
            tiles_per_chunk=4,
            m_tiles=32,
            input_off=4096,
            recv_off=8192,
            slice_bytes=4096,
        )
        for bad_trait in (
            TraitSpec(pipeline="compv4", split_k=2),
            TraitSpec(pipeline="compv4", persistent=True),
        ):
            ug = UniversalGemmSpec(
                name="bad_hook_trait",
                tile=TileSpec(64, 64, 16, 2, 2, 1, 16, 16, 16),
                trait=bad_trait,
            )
            object.__setattr__(ug, "_comm_hook", hook)
            with self.assertRaises(ValueError):
                build_universal_gemm(ug, arch="gfx942")

        bs = BlockScaleGemmSpec(512, 512, 512, quant_mode="abquant", name="bad_bs_hook")
        ag_hook = AllGatherConsumerHook(
            ranks=8,
            rows_per_owner=4,
            chunks_per_owner=2,
            tiles_per_owner=4,
            gen_off=512,
        )
        object.__setattr__(bs, "_comm_hook", ag_hook)
        with self.assertRaises(ValueError):
            build_block_scale_gemm(bs, arch="gfx942")

    def test_arch_feature_suffix_k4096_tile_and_epilogue_shape_guard(self) -> None:
        """Accept target feature suffixes, guard K>=4096 tile on gfx942, and check aux epilogue shapes."""
        from rocke.dispatch.families.distributed import extract_fold_epilogue
        from rocke.helpers.fusion_ir import FusionGraph, FusionOp, FusionTensor

        spec_feat = select_gemm_allreduce_spec(
            4096, 4096, 2048, ranks=8, arch="gfx942:sramecc+:xnack-"
        )
        self.assertEqual(spec_feat.gemm_plain.gemm.tile.tile_m, 128)
        mod_feat = build_gemm_allreduce(spec_feat, arch="gfx942:sramecc+:xnack-")
        self.assertIn("fold", mod_feat.companions)

        spec_942_k4 = select_gemm_allreduce_spec(
            8192, 8192, 4096, ranks=8, arch="gfx942"
        )
        self.assertEqual(
            (
                spec_942_k4.gemm_plain.gemm.tile.tile_m,
                spec_942_k4.gemm_plain.gemm.tile.tile_n,
                spec_942_k4.gemm_plain.gemm.tile.tile_k,
            ),
            (128, 128, 64),
        )
        spec_950_k4 = select_gemm_allreduce_spec(
            8192, 8192, 4096, ranks=4, arch="gfx950"
        )
        self.assertEqual(
            (
                spec_950_k4.gemm_plain.gemm.tile.tile_m,
                spec_950_k4.gemm_plain.gemm.tile.tile_n,
                spec_950_k4.gemm_plain.gemm.tile.tile_k,
            ),
            (128, 256, 64),
        )

        # extract_fold_epilogue must reject mismatched aux dtype or 2-D shape.
        bad_g = FusionGraph(
            tensors={
                "rs": FusionTensor("rs", (512, 4096), "bf16"),
                "res_bad_shape": FusionTensor("res_bad_shape", (256, 4096), "bf16"),
                "res_bad_dtype": FusionTensor("res_bad_dtype", (512, 4096), "fp16"),
                "out": FusionTensor("out", (512, 4096), "bf16"),
            },
            ops={
                "res_op": FusionOp(
                    name="res_op",
                    kind="rocke_kernel",
                    inputs=("rs", "res_bad_shape"),
                    outputs=("out",),
                    attrs={"kernel": "residual_add"},
                )
            },
            inputs=("rs", "res_bad_shape"),
            outputs=("out",),
        )
        self.assertIsNone(
            extract_fold_epilogue(
                bad_g, "rs", list(bad_g.ops.values()), row_width=4096, dtype="bf16"
            )
        )
        bad_g2 = FusionGraph(
            tensors=bad_g.tensors,
            ops={
                "res_op": FusionOp(
                    name="res_op",
                    kind="rocke_kernel",
                    inputs=("rs", "res_bad_dtype"),
                    outputs=("out",),
                    attrs={"kernel": "residual_add"},
                )
            },
            inputs=("rs", "res_bad_dtype"),
            outputs=("out",),
        )
        self.assertIsNone(
            extract_fold_epilogue(
                bad_g2, "rs", list(bad_g2.ops.values()), row_width=4096, dtype="bf16"
            )
        )

        # emit_chunk_major_schedule rejects non-pow2 m_tiles when chunks_per_owner == 1.
        from rocke.core.ir import IRBuilder
        from rocke.instances.common._distributed_sdma_helpers import (
            emit_chunk_major_schedule,
        )

        b_sched = IRBuilder("sched_pow2_check", capture_loc=False)
        with self.assertRaisesRegex(ValueError, "m_tiles must be a power of two"):
            emit_chunk_major_schedule(
                b_sched,
                bid_y=b_sched.const_i32(0),
                rank_val=b_sched.const_i32(0),
                ranks=8,
                rows_per_owner=3,
                chunks_per_owner=1,
                m_tiles=24,
            )

        # Manual gather_wire_dtype="fp8" rejects wait_chunks that does not divide grid_x.
        import dataclasses

        fp8_base = select_gemm_allreduce_spec(
            2048,
            2048,
            2048,
            ranks=8,
            dtype="bf16",
            arch="gfx942",
            pipelined=True,
            gather_wire_dtype="fp8",
        )
        with self.assertRaisesRegex(ValueError, "wait_chunks"):
            dataclasses.replace(
                fp8_base,
                fold=dataclasses.replace(fp8_base.fold, unroll=1, wait_chunks=256),
            )

        # PortfolioCache separates pipelined=False from pipelined=True.
        from rocke.dispatch.families.distributed import (
            PortfolioCache,
            compile_portfolio,
            default_gemm_allreduce_bindings,
            gemm_allreduce_graph,
        )
        from rocke.helpers.distributed import Machine, Reduction

        expr: object = 1
        for r_idx in range(2, 8):
            expr = (r_idx, expr)
        rule = Reduction({(0,): (0, expr)}, {(0,): 0}, True, frozenset(range(8)))
        nodes = (0,) * 8
        g_ar = gemm_allreduce_graph((2048, 2048, 2048), dtype="bf16")
        sz_ar, b_ar = default_gemm_allreduce_bindings((2048, 2048, 2048), nodes, rule)
        machine = Machine(nodes, local_per_byte=0.25, net_start=1, net_per_byte=0.5)
        cache = PortfolioCache()
        providers = {"sdma_available": True, "uncached_window": True}
        cal = lambda cands: {c: float(i + 1) for i, c in enumerate(cands)}
        r0 = compile_portfolio(
            g_ar,
            sz_ar,
            {},
            machine,
            bindings=b_ar,
            providers=providers,
            arch="gfx942",
            pipelined=False,
            calibrate=cal,
            cache=cache,
        )
        r1 = compile_portfolio(
            g_ar,
            sz_ar,
            {},
            machine,
            bindings=b_ar,
            providers=providers,
            arch="gfx942",
            pipelined=True,
            calibrate=cal,
            cache=cache,
        )
        self.assertFalse(r0.cache_hit)
        self.assertFalse(r1.cache_hit)
        self.assertNotEqual(r0.cache_key, r1.cache_key)
        self.assertEqual(len(cache), 2)

    def test_store_ordering_and_flag_wait_ge_backend_parity(self) -> None:
        """global_store(ordering=...) and global_flag_wait_ge lower identically across backends."""
        import os

        from rocke import lower_kernel_to_llvm
        from rocke.core.ir import I32, IRBuilder, PtrType
        from rocke.core.lower_hip import lower_kernel_to_hip

        b = IRBuilder("publish_generation", capture_loc=False)
        flag = b.param("flag", PtrType(I32, "global"))
        generation = b.param("generation", I32)
        idx = b.const_i32(0)
        b.global_store(flag, idx, generation, align=4, ordering="monotonic")
        b.global_flag_wait_ge(flag, idx, generation)
        b.ret()
        verify_or_raise(b.kernel)

        from rocke.core.native_engine import native_lowering_available

        has_cpp = native_lowering_available()

        prev_backend = os.environ.get("ROCKE_BACKEND")
        prev_strict = os.environ.get("ROCKE_CPP_STRICT")
        try:
            os.environ["ROCKE_CPP_STRICT"] = "1"
            for flavor in ("llvm20", "llvm22", "llvm23", "llvm24"):
                os.environ["ROCKE_BACKEND"] = "python"
                ir_py = lower_kernel_to_llvm(
                    b.kernel, arch="gfx942", llvm_flavor=flavor
                )
                self.assertIn("store atomic i32", ir_py)
                self.assertIn("monotonic", ir_py)
                self.assertIn("icmp sge i32", ir_py)
                if has_cpp:
                    os.environ["ROCKE_BACKEND"] = "cpp"
                    ir_cpp = lower_kernel_to_llvm(
                        b.kernel, arch="gfx942", llvm_flavor=flavor
                    )
                    self.assertEqual(ir_py, ir_cpp, f"C++ parity mismatch on {flavor}")

            os.environ["ROCKE_BACKEND"] = "python"
            hip_py = lower_kernel_to_hip(b.kernel, arch="gfx942")
            self.assertIn("__hip_atomic_store", hip_py)
            self.assertIn("__ATOMIC_RELAXED", hip_py)
            self.assertIn("< generation", hip_py)
            self.assertNotIn("!= generation", hip_py)
            if has_cpp:
                from rocke.core.ir_serialize import serialize
                from rocke.core.native_engine import lower_serialized_ir_to_hip

                hip_cpp = lower_serialized_ir_to_hip(serialize(b.kernel), "gfx942")
                self.assertEqual(hip_py, hip_cpp)
        finally:
            if prev_backend is None:
                os.environ.pop("ROCKE_BACKEND", None)
            else:
                os.environ["ROCKE_BACKEND"] = prev_backend
            if prev_strict is None:
                os.environ.pop("ROCKE_CPP_STRICT", None)
            else:
                os.environ["ROCKE_CPP_STRICT"] = prev_strict

    def test_portfolio_pattern_matching_tensor_contract_and_fallback_factory(
        self,
    ) -> None:
        """Pattern matching, layout/stride preservation, public-output opt-in, and callable fallback."""
        from rocke.dispatch.families.distributed import (
            FUSED_REGISTERED,
            NATIVE_REGISTERED,
            compile_portfolio,
            default_gemm_allreduce_bindings,
            gemm_allreduce_graph,
            gemm_allreduce_rmsnorm_graph,
            optimize_distributed_graph,
        )
        from rocke.helpers.distributed import Local, Machine, Reduction, Tile
        from rocke.helpers.fusion_ir import FusionTensor, build_graph

        nodes = (0,) * 8
        machine = Machine(nodes, local_per_byte=0.25, net_start=1, net_per_byte=0.5)
        expr: object = 1
        for r_idx in range(2, 8):
            expr = (r_idx, expr)
        rule = Reduction({(0,): (0, expr)}, {(0,): 0}, True, frozenset(range(8)))
        providers = {"sdma_available": True, "uncached_window": True}
        factories = {
            "native-reference": lambda: "ref",
            NATIVE_REGISTERED: lambda: "native",
            FUSED_REGISTERED: lambda: "fused",
        }
        cal = lambda cands: {c: (1.0 if c == FUSED_REGISTERED else 5.0) for c in cands}

        # 1. Two-input subtraction with GEMM-compatible shapes must NOT match GEMM->AllReduce.
        g_sub = build_graph(
            tensors=[
                FusionTensor("A", (2048, 2048), "bf16"),
                FusionTensor("B", (2048, 2048), "bf16"),
                FusionTensor("C", (2048, 2048), "bf16"),
                FusionTensor("Y", (2048, 2048), "bf16"),
            ],
            ops=[
                FusionOp(
                    "sub", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_sub"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
                ),
            ],
            inputs=("A", "B"),
            outputs=("Y",),
        )
        sz_sub, b_sub = default_gemm_allreduce_bindings((2048, 2048, 2048), nodes, rule)
        b_sub["bf16_sub"] = b_sub.pop("bf16_gemm")
        res_sub = compile_portfolio(
            g_sub,
            sz_sub,
            {},
            machine,
            bindings=b_sub,
            providers=providers,
            factories=factories,
            calibrate=cal,
            arch="gfx942",
        )
        self.assertEqual(res_sub.chosen_backend, "native-reference")
        self.assertIsNotNone(res_sub.fallback_reason)

        # 2. Unary kernel followed by AllReduce must fall back cleanly without IndexError.
        g_unary = build_graph(
            tensors=[
                FusionTensor("A", (2048, 1024), "bf16"),
                FusionTensor("C", (2048, 1024), "bf16"),
                FusionTensor("Y", (2048, 1024), "bf16"),
            ],
            ops=[
                FusionOp("u", "rocke_kernel", ("A",), ("C",), {"kernel": "silu"}),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
                ),
            ],
            inputs=("A",),
            outputs=("Y",),
        )
        sz_u = {Tile("A", r, (0,)): 2048 * 1024 * 2 for r in range(8)}
        b_u = {
            "silu": Local(
                lambda _op, layouts: (
                    (Tile("C", t.rank, (0,)), (t,), 2048 * 1024 * 2)
                    for t in layouts["A"]
                )
            ),
            "trace": rule,
        }
        res_unary = compile_portfolio(
            g_unary,
            sz_u,
            {},
            machine,
            bindings=b_u,
            providers=providers,
            factories=factories,
            calibrate=cal,
            arch="gfx942",
        )
        self.assertEqual(res_unary.chosen_backend, "native-reference")
        self.assertIsNotNone(res_unary.fallback_reason)

        # 3. Default optimize_distributed_graph / compile_portfolio preserves replicated public output Z.
        g_tp = gemm_allreduce_rmsnorm_graph((2048, 1024, 512), public_ar=False)
        opt_default, info_default = optimize_distributed_graph(g_tp, ranks=8)
        self.assertFalse(info_default["rewritten"])
        self.assertEqual(opt_default.tensors["Z"].shape, (2048, 1024))

        # 4. Strided external residual R cannot be row-sharded in place; its layout/strides
        #    are preserved and the graph stays on the native fallback path.
        g_strided = build_graph(
            tensors=[
                FusionTensor("A", (2048, 512), "bf16"),
                FusionTensor("B", (1024, 512), "bf16"),
                FusionTensor("C", (2048, 1024), "bf16"),
                FusionTensor("Y", (2048, 1024), "bf16"),
                FusionTensor(
                    "R", (2048, 1024), "bf16", layout="strided", strides=(1, 2048)
                ),
                FusionTensor("G", (1024,), "bf16"),
                FusionTensor("Z", (2048, 1024), "bf16"),
            ],
            ops=[
                FusionOp(
                    "gemm", "rocke_kernel", ("A", "B"), ("C",), {"kernel": "bf16_gemm"}
                ),
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("C",),
                    ("Y",),
                    {"reduction_reference": "trace"},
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
            outputs=("Z",),
        )
        opt_strided, info_strided = optimize_distributed_graph(
            g_strided, ranks=8, allow_sharded_output=True
        )
        self.assertFalse(info_strided["rewritten"])
        self.assertEqual(opt_strided.tensors["R"].shape, (2048, 1024))
        self.assertEqual(opt_strided.tensors["R"].strides, (1, 2048))
        self.assertEqual(opt_strided.tensors["R"].layout, "strided")

        sz_s, b_s = default_gemm_allreduce_bindings((2048, 1024, 512), nodes, rule)
        for r in range(8):
            sz_s[Tile("R", r, (0,))] = 2048 * 1024 * 2
            sz_s[Tile("G", r, (0,))] = 1024 * 2
        b_s["residual_rmsnorm"] = Local(
            lambda _op, layouts: (
                (
                    Tile("Z", t.rank, t.key),
                    (t, Tile("R", t.rank, (0,)), Tile("G", t.rank, (0,))),
                    2048 * 1024 * 2,
                )
                for t in layouts["Y"]
            )
        )
        res_strided = compile_portfolio(
            g_strided,
            sz_s,
            {},
            machine,
            bindings=b_s,
            providers=providers,
            factories={"native-reference": lambda: "ref"},
            allow_sp_rewrite=True,
            arch="gfx942",
        )
        self.assertEqual(res_strided.chosen_backend, "native-reference")
        self.assertIsNotNone(res_strided.fallback_reason)

        # 5. Missing native fallback factory must raise ValueError even when SDMA is unavailable.
        g_ar = gemm_allreduce_graph((2048, 1024, 512), dtype="bf16")
        sz_ar, b_ar = default_gemm_allreduce_bindings((2048, 1024, 512), nodes, rule)
        with self.assertRaisesRegex(ValueError, "native fallback"):
            compile_portfolio(
                g_ar,
                sz_ar,
                {},
                machine,
                bindings=b_ar,
                providers={"sdma_available": False, "uncached_window": False},
                factories={FUSED_REGISTERED: lambda: "fused"},
                arch="gfx942",
            )

        # 6. Routed RS -> AllGather Exchange must NOT collapse into AllReduce;
        #    identity Exchange routes DO collapse; rejected RS/AG require matching native fallback.
        from rocke.dispatch.families.distributed import (
            NATIVE_AG_GEMM,
            NATIVE_RS,
            allgather_gemm_graph,
            default_allgather_gemm_bindings,
            default_reducescatter_bindings,
            gemm_reducescatter_graph,
        )
        from rocke.helpers.distributed import Exchange

        nodes4 = (0,) * 4
        m4 = Machine(nodes4)
        rs_rule = Reduction(
            {(i,): (((0, 1), 2), 3) for i in range(4)},
            {(i,): i for i in range(4)},
            False,
            frozenset(range(4)),
        )
        g_rs4 = gemm_reducescatter_graph((2048, 1024, 512), ranks=4, with_update=False)
        sz_rs4, b_rs4 = default_reducescatter_bindings(
            (2048, 1024, 512), nodes4, rs_rule, with_update=False
        )
        g_rs_ag = build_graph(
            inputs=g_rs4.inputs,
            outputs=("Y",),
            tensors=[*g_rs4.tensors.values(), FusionTensor("Y", (2048, 1024), "bf16")],
            ops=[
                *g_rs4.topological_ops(),
                FusionOp("gather", "all_gather", ("S",), ("Y",), {}),
            ],
        )
        rot_routes = {
            Tile("S", src, (src,)): tuple((dst, ((src + 1) % 4,)) for dst in range(4))
            for src in range(4)
        }
        id_routes = {
            Tile("S", src, (src,)): tuple((dst, (src,)) for dst in range(4))
            for src in range(4)
        }
        _, info_rot = optimize_distributed_graph(
            g_rs_ag, ranks=4, contracts={"gather": Exchange(rot_routes)}, bindings=b_rs4
        )
        self.assertFalse(info_rot["rewritten"])
        _, info_id = optimize_distributed_graph(
            g_rs_ag, ranks=4, contracts={"gather": Exchange(id_routes)}, bindings=b_rs4
        )
        self.assertTrue(info_id["rewritten"])
        with self.assertRaisesRegex(ValueError, "native-reference"):
            compile_portfolio(
                g_rs_ag,
                sz_rs4,
                {"gather": Exchange(rot_routes)},
                m4,
                bindings=b_rs4,
                providers=providers,
                factories={
                    NATIVE_REGISTERED: lambda: "native",
                    FUSED_REGISTERED: lambda: "fused",
                },
                calibrate=lambda _: {NATIVE_REGISTERED: 2.0, FUSED_REGISTERED: 1.0},
                arch="gfx942",
            )
        g_strided_rs = build_graph(
            tensors=[
                (
                    FusionTensor(
                        t.name, t.shape, t.dtype, layout="strided", strides=(1, 2048)
                    )
                    if t.name == "A"
                    else t
                )
                for t in g_rs4.tensors.values()
            ],
            ops=list(g_rs4.topological_ops()),
            inputs=g_rs4.inputs,
            outputs=g_rs4.outputs,
        )
        with self.assertRaisesRegex(ValueError, NATIVE_RS):
            compile_portfolio(
                g_strided_rs,
                sz_rs4,
                {},
                m4,
                bindings=b_rs4,
                providers=providers,
                factories={NATIVE_REGISTERED: lambda: "wrong"},
                arch="gfx942",
            )
        g_ag4 = allgather_gemm_graph(512, 1024, 512, ranks=4)
        sz_ag4, b_ag4 = default_allgather_gemm_bindings(512, 1024, 512, nodes4)
        g_bad_ag = build_graph(
            tensors=[
                FusionTensor(t.name, (1, 1), t.dtype) if t.name == "A_local" else t
                for t in g_ag4.tensors.values()
            ],
            ops=list(g_ag4.topological_ops()),
            inputs=g_ag4.inputs,
            outputs=g_ag4.outputs,
        )
        with self.assertRaisesRegex(ValueError, NATIVE_AG_GEMM):
            compile_portfolio(
                g_bad_ag,
                sz_ag4,
                {},
                m4,
                bindings=b_ag4,
                providers=providers,
                factories={NATIVE_REGISTERED: lambda: "wrong"},
                arch="gfx942",
            )

    def test_direct_producer_geometry_and_window_offset_guards(self) -> None:
        """Direct DistGemmSpec derives tile/grid/block from actual kernel and guards [0, 4096)."""
        import dataclasses

        from rocke.instances import CommSpec, make_window_layout

        for dt in ("fp32", "int8"):
            spec = DistGemmSpec(512, 64, 128, dtype=dt, fused=False)
            self.assertEqual(spec.effective_tile, (32, 32))
            self.assertEqual(spec.grid, (2, 16, 1))
            self.assertEqual(spec.block_size, 256)
            kern = build_dist_gemm(spec, arch="gfx942")
            self.assertEqual(kern.attrs.get("workgroup_size"), 256)
            verify_or_raise(kern)

        spec_fp8 = DistGemmSpec(512, 64, 128, dtype="fp8", fused=False)
        self.assertEqual(spec_fp8.effective_tile, (16, 16))
        self.assertEqual(spec_fp8.grid, (4, 32, 1))
        self.assertEqual(spec_fp8.block_size, 64)
        verify_or_raise(build_dist_gemm(spec_fp8, arch="gfx942"))

        # Default fused DistGemmSpec resolves recv_off away from the [0, 4096) control header.
        fused_default = DistGemmSpec(512, 64, 128, dtype="bf16", fused=True)
        total_bytes = 2 * 512 * 64
        self.assertGreaterEqual(fused_default.comm.input_off, 4096)
        self.assertGreaterEqual(
            fused_default.comm.recv_off, fused_default.comm.input_off + total_bytes
        )
        self.assertEqual(fused_default.comm.slice_bytes, total_bytes // 8)
        verify_or_raise(build_dist_gemm(fused_default, arch="gfx942"))

        # Explicit offsets touching control header or overlapping input_off are rejected.
        with self.assertRaisesRegex(ValueError, "4096"):
            DistGemmSpec(
                512,
                64,
                128,
                comm=CommSpec(ranks=8, input_off=0, recv_off=81920),
                fused=True,
            )
        with self.assertRaisesRegex(ValueError, "4096"):
            DistGemmSpec(
                512,
                64,
                128,
                comm=CommSpec(ranks=8, input_off=4096, recv_off=512),
                fused=True,
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            DistGemmSpec(
                512,
                64,
                128,
                comm=CommSpec(ranks=8, input_off=4096, recv_off=8192),
                fused=True,
            )

        # Undersized AllGather output layout and overlapping/misaligned WindowLayout control slots fail fast.
        ag_spec = select_allgather_gemm_spec(2048, 256, 128, ranks=4, arch="gfx942")
        undersized = make_window_layout(
            ag_spec.layout.total_bytes,
            ranks=4,
            output_total_bytes=ag_spec.layout.total_bytes // 2,
        )
        with self.assertRaisesRegex(ValueError, "output_slice_bytes"):
            dataclasses.replace(ag_spec, layout=undersized)
        for bad_ctl in (
            {"gen_gather_off": 1024},
            {"ag_gen_off": 1536},
            {"ag_done_off": 2048},
            {"ag_gen_off": 2050},
            {"ag_done_off": 4092},
        ):
            with self.assertRaises(ValueError):
                dataclasses.replace(ag_spec.layout, **bad_ctl)

    def test_unfused_reducescatter_emits_scatter_and_wsp3_rejected_with_comm_hook(
        self,
    ) -> None:
        """Unfused ReduceScatter includes scatter+fold+rs_barrier; wsp3 rejects _comm_hook."""
        from rocke.instances.common.gemm_universal import (
            DataSpec,
            TileSpec,
            TraitSpec,
            UniversalGemmSpec,
            build_universal_gemm,
        )

        spec_rs = select_gemm_allreduce_spec(
            384,
            256,
            128,
            ranks=8,
            arch="gfx942",
            collective="reduce_scatter",
            pipelined=True,
        )
        self.assertIsNone(spec_rs.gemm_fused)
        self.assertEqual(spec_rs.fold.wait_chunks, 0)
        mod_rs = build_gemm_allreduce(spec_rs, arch="gfx942")
        self.assertEqual(
            set(mod_rs.companions.keys()), {"scatter", "fold", "rs_barrier"}
        )
        self.assertEqual(
            [p.name for p in mod_rs.companions["scatter"].params],
            ["dev_comm", "window", "rank"],
        )
        for kern in mod_rs.kernels:
            verify_or_raise(kern)

        wsp3_gemm = UniversalGemmSpec(
            name="test_wsp3",
            tile=TileSpec(128, 128, 64, 2, 2, 1, 16, 16, 32),
            trait=TraitSpec(
                pipeline="wsp3",
                scheduler="intrawave",
                epilogue="direct",
                pad_m=False,
                pad_n=False,
                pad_k=False,
            ),
            data=DataSpec("fp16", "fp16", "fp16", "fp32"),
        )
        with self.assertRaisesRegex(ValueError, "wsp3"):
            DistGemmSpec(1024, 1024, 128, dtype="fp16", gemm=wsp3_gemm, fused=True)

        with self.assertRaisesRegex(ValueError, "wsp3"):
            DistGemmSpec(1024, 1024, 128, dtype="fp16", gemm=wsp3_gemm, fused=False)

        import dataclasses

        from rocke.instances.common._distributed_sdma_helpers import SdmaProducerHook

        hooked = dataclasses.replace(wsp3_gemm)
        object.__setattr__(
            hooked,
            "_comm_hook",
            SdmaProducerHook(
                ranks=8,
                rows_per_owner=1,
                chunks_per_owner=1,
                tiles_per_chunk=8,
                m_tiles=8,
                input_off=4096,
                recv_off=4096 + 2 * 1024 * 1024,
                slice_bytes=2 * 1024 * 1024 // 8,
            ),
        )
        with self.assertRaisesRegex(ValueError, "wsp3"):
            build_universal_gemm(hooked, arch="gfx950")

    def test_allgather_ack_epoch_and_producer_rollover_free_ir(self) -> None:
        """AllGather emits receiver ack wait/store; producer RSIG ticket uses cyclic serve_slot."""
        ag_spec = select_allgather_gemm_spec(2048, 256, 128, ranks=8, arch="gfx942")
        ag_mod = build_allgather_gemm(ag_spec, arch="gfx942")
        push_ops = [op.name for op in ag_mod.companions["ag_push"].body.ops]
        push_ir = lower_kernel_to_llvm(
            ag_mod.companions["ag_push"], arch="gfx942", llvm_flavor="llvm24"
        )
        self.assertIn("add nuw i64", push_ir)
        self.assertIn("icmp uge i64", push_ir)
        self.assertNotIn("add nsw i32", push_ir)
        self.assertNotIn("icmp sge i32", push_ir)
        self.assertTrue(any(n == "scf.if" for n in push_ops))

        cons_ir = lower_kernel_to_llvm(
            ag_mod.primary, arch="gfx942", llvm_flavor="llvm24"
        )
        self.assertIn("atomicrmw add ptr addrspace(1)", cons_ir)
        self.assertIn("store atomic i64", cons_ir)
        self.assertNotEqual(ag_spec.layout.ag_gen_off, ag_spec.layout.gen_gather_off)
        self.assertNotEqual(ag_spec.layout.ag_done_off, ag_spec.layout.gen_scatter_off)
        self.assertIn(f"i64 {ag_spec.layout.ag_sig_off}", cons_ir)
        self.assertIn("add nuw i64", cons_ir)
        self.assertNotIn("sub nsw i64", cons_ir)
        self.assertNotIn("mul nsw i64", cons_ir)

        # Producer RSIG with chunks > 1 uses cyclic serve_slot (0..C-1 -> 0) with no iter_idx shift.
        ar_spec = select_gemm_allreduce_spec(
            8192, 8192, 2048, ranks=8, arch="gfx942", pipelined=True
        )
        assert ar_spec.gemm_fused is not None
        self.assertEqual(ar_spec.gemm_fused.comm.chunks_per_owner, 8)
        prod_k = build_dist_gemm(ar_spec.gemm_fused, arch="gfx942")
        verify_or_raise(prod_k)
        # Verify wait-free lock-free remote_signal drainer has NO spin-wait (global_flag_wait_eq)
        # and uses cyclic mask (& 7) with no lshr by 6 (shift_tpc).
        prod_ir = lower_kernel_to_llvm(prod_k, arch="gfx942", llvm_flavor="llvm24")
        self.assertIn("and i32", prod_ir)
        self.assertNotIn("lshr i32 %atomic", prod_ir)
        self.assertNotIn(
            "icmp eq i32",
            prod_ir.split("cco_sdma_put_ptr_rsig")[0].split("sdma_drain")[-1],
        )
        # Verify transport barriers use 64-bit unsigned generations (no 32-bit signed sge).
        from rocke.instances import TransportSpec

        tr_k = build_transport(
            TransportSpec(mode="gather", layout=ar_spec.layout), arch="gfx942"
        )
        tr_ir = lower_kernel_to_llvm(tr_k, arch="gfx942", llvm_flavor="llvm24")
        self.assertIn("add nuw i64", tr_ir)
        self.assertIn("icmp uge i64", tr_ir)
        self.assertNotIn("icmp sge i32", tr_ir)

    def test_ordered_fold_and_row_norm_carry_descriptor_and_epilogue_dtype(
        self,
    ) -> None:
        """Row-norm carries orders/group_shift; fp8 wire preserves BiasAdd; Cast sets out ptr type."""
        from rocke.core.ir import BF16, F32, PtrType
        from rocke.helpers.fuse import BiasAdd, Cast

        # 1. Both row-norm builders accept orders and group_shift.
        for kind, ops in (
            ("residual_rmsnorm", ()),
            ("rmsnorm", ()),
            ("layernorm", (BiasAdd(param_name="bias", dtype="bf16"),)),
        ):
            fn_spec = OrderedFoldSpec(
                shard_elems=4096,
                ranks=4,
                dtype="bf16",
                block_size=256,
                vec=4,
                wait_chunks=0,
                epilogue=FoldEpilogueSpec(kind=kind, row_width=1024, ops=ops),
            )
            k_norm = build_ordered_fold(fn_spec, arch="gfx942")
            verify_or_raise(k_norm)
            p_names = [p.name for p in k_norm.params]
            self.assertIn("orders", p_names)
            self.assertIn("group_shift", p_names)
            self.assertNotIn("dev_comm", p_names)

        # 2. gather_wire_dtype="fp8" preserves pointwise BiasAdd parameter.
        fp8_bias = select_gemm_allreduce_spec(
            4096,
            1024,
            512,
            ranks=8,
            dtype="bf16",
            arch="gfx942",
            pipelined=True,
            gather_wire_dtype="fp8",
            fold_epilogue=FoldEpilogueSpec(
                kind="pointwise", row_width=1024, ops=(BiasAdd("bias", dtype="bf16"),)
            ),
        )
        mod_fp8_bias = build_gemm_allreduce(fp8_bias, arch="gfx942")
        fold_params = {p.name: p.type for p in mod_fp8_bias.companions["fold"].params}
        self.assertIn("bias", fold_params)
        verify_or_raise(mod_fp8_bias.companions["fold"])

        # Incompatible non-BF16 Cast with gather_wire_dtype="fp8" is rejected.
        with self.assertRaisesRegex(ValueError, "BF16 fold output"):
            select_gemm_allreduce_spec(
                4096,
                1024,
                512,
                ranks=8,
                dtype="bf16",
                arch="gfx942",
                pipelined=True,
                gather_wire_dtype="fp8",
                fold_epilogue=FoldEpilogueSpec(
                    kind="pointwise",
                    row_width=1024,
                    ops=(Cast(BF16, F32),),
                ),
            )

        # 3. FP32 fold with terminal BF16 Cast declares out: ptr<bf16, global> and align 2.
        cast_spec = OrderedFoldSpec(
            shard_elems=1024,
            ranks=4,
            dtype="fp32",
            input_off=4096,
            recv_off=4096 + 16384,
            block_size=256,
            vec=1,
            epilogue=FoldEpilogueSpec(
                kind="pointwise",
                row_width=256,
                ops=(Cast(F32, BF16),),
            ),
        )
        self.assertEqual(cast_spec.output_ir_type, BF16)
        self.assertEqual(cast_spec.output_elem_bytes, 2)
        cast_k = build_ordered_fold(cast_spec, arch="gfx942")
        verify_or_raise(cast_k)
        out_param = next(p for p in cast_k.params if p.name == "out")
        self.assertEqual(out_param.type, PtrType(BF16, "global"))
        cast_ir = lower_kernel_to_llvm(cast_k, arch="gfx942", llvm_flavor="llvm24")
        self.assertRegex(
            cast_ir, r"store bfloat %\w+, ptr addrspace\(1\) %gep\.\d+, align 2"
        )
        self.assertNotRegex(cast_ir, r"store bfloat .*, align 4")

        # Non-terminal Cast is rejected.
        with self.assertRaisesRegex(ValueError, "final op"):
            OrderedFoldSpec(
                shard_elems=1024,
                ranks=4,
                dtype="fp32",
                epilogue=FoldEpilogueSpec(
                    kind="pointwise",
                    row_width=256,
                    ops=(Cast(F32, BF16), BiasAdd("bias", dtype="bf16")),
                ),
            )

    def test_portfolio_cache_qualifies_tree_layout_binary_and_opaque_bindings(
        self,
    ) -> None:
        """Cache key includes tree contents, strides, binary digests; opaque bindings bypass cache."""
        from rocke.dispatch.families.distributed import (
            FUSED_REGISTERED,
            NATIVE_REGISTERED,
            PortfolioCache,
            compile_portfolio,
            default_gemm_allreduce_bindings,
            gemm_allreduce_graph,
        )
        from rocke.helpers.distributed import Local, Machine, Reduction, Tile
        from rocke.helpers.fusion_ir import FusionTensor, build_graph

        nodes = (0, 0, 0, 0)
        machine = Machine(nodes, local_per_byte=0.25, net_start=1, net_per_byte=0.5)
        shape = (2048, 1024, 512)
        rule_a = Reduction(
            {(0,): (((0, 1), 2), 3)}, {(0,): 0}, True, frozenset(range(4))
        )
        rule_b = Reduction(
            {(0,): (((0, 2), 1), 3)}, {(0,): 0}, True, frozenset(range(4))
        )
        g = gemm_allreduce_graph(shape, dtype="bf16")
        sz_a, b_a = default_gemm_allreduce_bindings(shape, nodes, rule_a)
        sz_b, b_b = default_gemm_allreduce_bindings(shape, nodes, rule_b)
        providers = {"sdma_available": True, "uncached_window": True}
        factories = {NATIVE_REGISTERED: lambda: "nat", FUSED_REGISTERED: lambda: "fus"}
        calls = 0

        def cal_ok(cands):
            nonlocal calls
            calls += 1
            return {NATIVE_REGISTERED: 5.0, FUSED_REGISTERED: 1.0}

        cache = PortfolioCache()
        r0 = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertFalse(r0.cache_hit)
        self.assertEqual(r0.chosen_backend, FUSED_REGISTERED)
        self.assertEqual(calls, 1)

        # Exact repeat hits cache.
        r_hit = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertTrue(r_hit.cache_hit)
        self.assertEqual(calls, 1)

        # 1. Changing reduction tree (((0,1),2),3) -> (((0,2),1),3) misses cache.
        r_tree = compile_portfolio(
            g,
            sz_b,
            {},
            machine,
            bindings=b_b,
            providers=providers,
            factories=factories,
            calibrate=lambda cands: (
                calls.__class__(0),
                {NATIVE_REGISTERED: 5.0, FUSED_REGISTERED: None},
            )[1],
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertFalse(r_tree.cache_hit)
        self.assertNotEqual(r0.cache_key, r_tree.cache_key)
        self.assertEqual(r_tree.chosen_backend, NATIVE_REGISTERED)

        # 2. Changing HSACO digest misses cache with pipelined=True held fixed.
        r_bin = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v2"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertFalse(r_bin.cache_hit)
        self.assertNotEqual(r0.cache_key, r_bin.cache_key)
        self.assertEqual(calls, 2)

        # 3. Changing tensor strides/layout changes cache_key.
        g_strided = build_graph(
            tensors=[
                FusionTensor("A", (2048, 512), "bf16", strides=(512, 1)),
                FusionTensor("B", (1024, 512), "bf16", strides=(512, 1)),
                FusionTensor("C", (2048, 1024), "bf16", strides=(1024, 1)),
                FusionTensor("Y", (2048, 1024), "bf16", strides=(1024, 1)),
            ],
            ops=list(g.topological_ops()),
            inputs=tuple(g.inputs),
            outputs=tuple(g.outputs),
        )
        r_stride = compile_portfolio(
            g_strided,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertFalse(r_stride.cache_hit)
        self.assertNotEqual(r0.cache_key, r_stride.cache_key)
        self.assertEqual(calls, 3)

        # 4. Opaque binding without stable identifier bypasses cache reuse.
        opaque_bindings = {
            "bf16_gemm": Local(
                lambda op, layouts: (
                    (
                        Tile(op.outputs[0], t.rank, (0,)),
                        (Tile("A", t.rank, (0,)), Tile("B", t.rank, (0,))),
                        2048 * 1024 * 2,
                    )
                    for t in layouts["A"]
                )
            ),
            "trace": rule_a,
        }
        r_op1 = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=opaque_bindings,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        r_op2 = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=opaque_bindings,
            providers=providers,
            factories=factories,
            calibrate=cal_ok,
            cache=cache,
            hsaco_digests={"fused": "digest-v1"},
            arch="gfx942",
            pipelined=True,
        )
        self.assertFalse(r_op1.cache_hit)
        self.assertFalse(r_op2.cache_hit)
        self.assertEqual(calls, 5)

        # 5. Released opaque factory callable with fixed hsaco_digests must miss cache on replacement.
        class _SlotsLaunch:
            __slots__ = ("ver",)

            def __init__(self, ver: int) -> None:
                self.ver = ver

            def __call__(self) -> int:
                return self.ver

        rel_cache = PortfolioCache()
        rel_calls: list[int] = []
        v1 = _SlotsLaunch(1)
        p_rel1 = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories={NATIVE_REGISTERED: lambda: "native", FUSED_REGISTERED: v1},
            calibrate=lambda _: (
                rel_calls.append(1),
                {NATIVE_REGISTERED: 2.0, FUSED_REGISTERED: 1.0},
            )[1],
            cache=rel_cache,
            hsaco_digests={"fused": "same-hsaco"},
            arch="gfx942",
        )
        self.assertEqual(p_rel1(), 1)
        del v1, p_rel1
        v2 = _SlotsLaunch(2)
        p_rel2 = compile_portfolio(
            g,
            sz_a,
            {},
            machine,
            bindings=b_a,
            providers=providers,
            factories={NATIVE_REGISTERED: lambda: "native", FUSED_REGISTERED: v2},
            calibrate=lambda _: (
                rel_calls.append(2),
                {NATIVE_REGISTERED: 2.0, FUSED_REGISTERED: None},
            )[1],
            cache=rel_cache,
            hsaco_digests={"fused": "same-hsaco"},
            arch="gfx942",
        )
        self.assertFalse(p_rel2.cache_hit)
        self.assertEqual(rel_calls, [1, 2])
        self.assertEqual(p_rel2(), "native")

    def test_portfolio_contract_guards_and_cache_qualification(self) -> None:
        """Regress ReduceScatter/AllGather shape+dtype+output guards, cache factory ID, cast gather, and rank limits."""
        from dataclasses import replace

        from rocke.dispatch.families import distributed as d
        from rocke.helpers.distributed import Machine, Reduction
        from rocke.helpers.fuse import Cast, FusedEpilogue
        from rocke.helpers.fusion_ir import build_graph
        from rocke.instances import (
            AllGatherGemmSpec,
            build_allgather_gemm,
            make_window_layout,
            select_allgather_gemm_spec,
        )

        # Portfolio pattern and tensor contract guards: ReduceScatter shape, dtype, exported intermediate, AllGather panel shape, empty factories
        shape = (2048, 1024, 512)
        nodes = (0,) * 4
        rule = Reduction(
            {(0,): (((0, 1), 2), 3)}, {(0,): 0}, False, frozenset(range(4))
        )
        providers = {
            "sdma_available": True,
            "uncached_window": True,
            "fingerprint": "site",
        }
        rs_g = d.gemm_reducescatter_graph(shape, ranks=4, with_update=False)
        rs_sz, rs_b = d.default_reducescatter_bindings(
            shape, nodes, rule, with_update=False
        )
        rs_fac = {
            "native-reference": lambda: -1,
            d.NATIVE_RS: lambda: 0,
            d.FUSED_RS: lambda: 1,
        }
        rs_cal = lambda _: {d.NATIVE_RS: 2, d.FUSED_RS: 1}

        for bad_g, want_backend in (
            (
                build_graph(
                    tensors=[
                        replace(t, shape=(1, 1)) if t.name == "S" else t
                        for t in rs_g.tensors.values()
                    ],
                    ops=rs_g.topological_ops(),
                    inputs=rs_g.inputs,
                    outputs=rs_g.outputs,
                ),
                d.NATIVE_RS,
            ),
            (
                build_graph(
                    tensors=[
                        replace(t, dtype="i32") if t.name == "S" else t
                        for t in rs_g.tensors.values()
                    ],
                    ops=rs_g.topological_ops(),
                    inputs=rs_g.inputs,
                    outputs=rs_g.outputs,
                ),
                d.NATIVE_RS,
            ),
            (
                build_graph(
                    tensors=list(rs_g.tensors.values()),
                    ops=rs_g.topological_ops(),
                    inputs=rs_g.inputs,
                    outputs=("C", "S"),
                ),
                "native-reference",
            ),
        ):
            res = d.compile_portfolio(
                bad_g,
                rs_sz,
                {},
                Machine(nodes),
                bindings=rs_b,
                providers=providers,
                arch="gfx942",
                factories=rs_fac,
                calibrate=rs_cal,
            )
            self.assertEqual(res.chosen_backend, want_backend)
            self.assertIsNotNone(res.fallback_reason)

        ag_g = d.allgather_gemm_graph(512, 1024, 512, ranks=4)
        ag_sz, ag_b = d.default_allgather_gemm_bindings(512, 1024, 512, nodes)
        bad_ag = build_graph(
            tensors=[
                replace(t, shape=(1, 1)) if t.name == "A_local" else t
                for t in ag_g.tensors.values()
            ],
            ops=ag_g.topological_ops(),
            inputs=ag_g.inputs,
            outputs=ag_g.outputs,
        )
        res_ag = d.compile_portfolio(
            bad_ag,
            ag_sz,
            {},
            Machine(nodes),
            bindings=ag_b,
            providers=providers,
            arch="gfx942",
            factories={d.NATIVE_AG_GEMM: lambda: 0, d.SDMA_OV_AG_GEMM: lambda: 1},
            calibrate=lambda _: {d.NATIVE_AG_GEMM: 2, d.SDMA_OV_AG_GEMM: 1},
        )
        self.assertEqual(res_ag.chosen_backend, d.NATIVE_AG_GEMM)

        # Explicit empty factories={} must raise ValueError; omitted factories=None is planning-only.
        with self.assertRaisesRegex(ValueError, "native fallback"):
            d.compile_portfolio(
                rs_g,
                rs_sz,
                {},
                Machine(nodes),
                bindings=rs_b,
                providers={"sdma_available": False},
                arch="gfx942",
                factories={},
            )
        plan_only = d.compile_portfolio(
            rs_g,
            rs_sz,
            {},
            Machine(nodes),
            bindings=rs_b,
            providers={"sdma_available": False},
            arch="gfx942",
            factories=None,
        )
        self.assertFalse(plan_only.executable)
        with self.assertRaisesRegex(RuntimeError, "planning-only"):
            plan_only()

        # PortfolioCache factory identity qualification: omitted hsaco_digests + opaque fused factory bypasses cache and re-qualifies.
        ar_g = d.gemm_allreduce_graph(shape)
        ar_sz, ar_b = d.default_gemm_allreduce_bindings(
            shape, nodes, replace(rule, replicate=True)
        )
        cache = d.PortfolioCache()
        calls: list[int] = []
        for version in (1, 2):

            def qualify(_cands, _v=version):
                calls.append(_v)
                return {
                    d.NATIVE_REGISTERED: 2,
                    d.FUSED_REGISTERED: 1 if _v == 1 else None,
                }

            chosen = d.compile_portfolio(
                ar_g,
                ar_sz,
                {},
                Machine(nodes),
                bindings=ar_b,
                providers=providers,
                arch="gfx942",
                factories={
                    d.NATIVE_REGISTERED: lambda: 0,
                    d.FUSED_REGISTERED: lambda v=version: v,
                },
                calibrate=qualify,
                cache=cache,
            )
        self.assertFalse(chosen.cache_hit)
        self.assertEqual(chosen.chosen_backend, d.NATIVE_REGISTERED)
        self.assertEqual(chosen(), 0)
        self.assertEqual(calls, [1, 2])

        # Width-changing Cast on native-wire AllReduce: width-changing Cast on native-wire AllReduce tracks output_slice_bytes in layout & gather.
        for src_dt, dst_dt, dst_bytes in (("bf16", "fp32", 4), ("fp32", "bf16", 2)):
            ep = FusedEpilogue(ops=(Cast(src_dtype=src_dt, dst_dtype=dst_dt),))
            sp8 = select_gemm_allreduce_spec(
                *shape, ranks=4, dtype=src_dt, arch="gfx942", fold_epilogue=ep
            )
            expected_out_slice = dst_bytes * sp8.fold.shard_elems
            self.assertEqual(sp8.layout.output_slice_bytes, expected_out_slice)
            mod8 = build_gemm_allreduce(sp8, arch="gfx942")
            g_ir = lower_kernel_to_llvm(
                mod8.companions["gather"], arch="gfx942", llvm_flavor="llvm24"
            )
            self.assertIn(f"i64 {expected_out_slice}", g_ir)

        # Communicator rank limits and AllGather symbol names: AllGather rejects mismatched layout.ranks and ranks > 64;
        # default AllGatherGemmSpec(4096, 1024, 512) has distinct primary & plain symbols.
        sp_ag = select_allgather_gemm_spec(2048, 256, 128, ranks=4, arch="gfx942")
        with self.assertRaisesRegex(ValueError, "layout.ranks"):
            replace(sp_ag, layout=make_window_layout(2 * 2048 * 128, ranks=2))
        with self.assertRaisesRegex(ValueError, "64"):
            select_allgather_gemm_spec(128 * 64, 128, 64, ranks=128, arch="gfx942")
        mod_ag_def = build_allgather_gemm(
            AllGatherGemmSpec(4096, 1024, 512), arch="gfx942"
        )
        self.assertNotEqual(
            mod_ag_def.primary.name, mod_ag_def.companions["plain_gemm"].name
        )

    def test_comm_ops_and_wait_u64_native_cpp_byte_parity(self) -> None:
        """All 5 comm.* ops, global_flag_wait_u64, and distributed modules match Python==C++ byte-for-byte."""
        import os

        from rocke import lower_kernel_to_llvm
        from rocke.core.ir import I32, I64, IRBuilder, PtrType
        from rocke.core.ir_serialize import serialize
        from rocke.core.lower_hip import lower_kernel_to_hip
        from rocke.core.native_engine import lower_serialized_ir as _shared_ll
        from rocke.core.native_engine import (
            lower_serialized_ir_to_hip,
            native_lowering_available,
        )
        from rocke.instances import build_allgather_gemm, select_allgather_gemm_spec
        from rocke.tests.lanes import BUILD_VARIANT, skip_until

        if not native_lowering_available():
            skip_until(
                BUILD_VARIANT, reason="shared C++ engine (librocke) not available"
            )

        kernels = []
        b = IRBuilder("k_put", capture_loc=False)
        dc, p, dw, do, sw, so, nb, q = (
            b.param("dc", I64),
            b.param("p", I32),
            b.param("dw", I64),
            b.param("dst_off", I64),
            b.param("sw", I64),
            b.param("so", I64),
            b.param("nb", I64),
            b.param("q", I32),
        )
        b.comm_put(dc, p, dw, do, sw, so, nb, q, remote_signal=False)
        b.comm_put(dc, p, dw, do, sw, so, nb, q, remote_signal=True)
        b.ret()
        kernels.append(("comm.put", b.kernel))

        b = IRBuilder("k_peer_ptr", capture_loc=False)
        w, p, off, out = (
            b.param("w", I64),
            b.param("p", I32),
            b.param("off", I64),
            b.param("out", PtrType(I32, "global")),
        )
        pp = b.comm_peer_ptr(w, p, off, I32)
        b.global_store(
            out, b.const_i32(0), b.global_load_i32(pp, b.const_i32(0)), align=4
        )
        b.ret()
        kernels.append(("comm.peer_ptr", b.kernel))

        b = IRBuilder("k_local_ptr", capture_loc=False)
        w, off, out = (
            b.param("w", I64),
            b.param("off", I64),
            b.param("out", PtrType(I32, "global")),
        )
        lp = b.comm_local_ptr(w, off, I32)
        b.global_store(
            out, b.const_i32(0), b.global_load_i32(lp, b.const_i32(0)), align=4
        )
        b.ret()
        kernels.append(("comm.local_ptr", b.kernel))

        b = IRBuilder("k_quiet", capture_loc=False)
        dc, p, q = b.param("dc", I64), b.param("p", I32), b.param("q", I32)
        b.comm_quiet(dc, p, q)
        b.ret()
        kernels.append(("comm.quiet", b.kernel))

        b = IRBuilder("k_wait_sig", capture_loc=False)
        dc, p, q, exp = (
            b.param("dc", I64),
            b.param("p", I32),
            b.param("q", I32),
            b.param("exp", I64),
        )
        b.comm_wait_signal(dc, p, q, exp)
        b.ret()
        kernels.append(("comm.wait_signal", b.kernel))

        b = IRBuilder("k_wait_u64", capture_loc=False)
        f, e = b.param("flag", PtrType(I64, "global")), b.param("exp", I64)
        b.global_store(f, b.const_i32(0), e, align=8, ordering="release")
        b.global_flag_wait_u64(f, b.const_i32(0), e, scope="system")
        b.ret()
        kernels.append(("global_flag_wait_u64", b.kernel))

        ag_mod = build_allgather_gemm(
            select_allgather_gemm_spec(2048, 256, 128, ranks=4, arch="gfx942"),
            arch="gfx942",
        )
        for k in ag_mod.kernels:
            kernels.append((k.name, k))

        prev_b = os.environ.get("ROCKE_BACKEND")
        prev_s = os.environ.get("ROCKE_CPP_STRICT")
        try:
            os.environ["ROCKE_CPP_STRICT"] = "1"
            for label, k in kernels:
                verify_or_raise(k)
                for flav in ("llvm20", "llvm22", "llvm23", "llvm24"):
                    os.environ["ROCKE_BACKEND"] = "python"
                    ir_p = lower_kernel_to_llvm(k, arch="gfx942", llvm_flavor=flav)
                    os.environ["ROCKE_BACKEND"] = "cpp"
                    ir_c = lower_kernel_to_llvm(k, arch="gfx942", llvm_flavor=flav)
                    self.assertEqual(
                        ir_p, ir_c, f"C++ parity mismatch on {label} {flav}"
                    )

            # Direct native HIP parity for global_flag_wait_u64
            for hip_name in ("global_flag_wait_u64",):
                hip_k = next(k for name, k in kernels if name == hip_name)
                self.assertEqual(
                    lower_kernel_to_hip(hip_k, arch="gfx942"),
                    lower_serialized_ir_to_hip(serialize(hip_k), "gfx942"),
                )

            # Malformed ordered-store verifier parity (vector value / under-aligned scalar)
            from rocke.core.ir import F32
            from rocke.core.verify import verify as py_verify

            b_vec = IRBuilder("bad_vec_ord_store", capture_loc=False)
            p_f = b_vec.param("p", PtrType(F32, "global"))
            v4 = b_vec.vec_pack([b_vec.const_f32(1.0)] * 4, F32)
            b_vec._op(
                "memref.global_store_typed",
                [p_f, b_vec.const_i32(0), v4],
                [],
                attrs={"align": 16, "ordering": "release"},
            )
            b_vec.ret()
            self.assertTrue(any(d.severity == "error" for d in py_verify(b_vec.kernel)))
            with self.assertRaises((ValueError, RuntimeError)):
                _shared_ll(serialize(b_vec.kernel), "gfx942", "llvm24")

            b_aln = IRBuilder("bad_align_ord_store", capture_loc=False)
            p_f2 = b_aln.param("p", PtrType(F32, "global"))
            b_aln._op(
                "memref.global_store_typed",
                [p_f2, b_aln.const_i32(0), b_aln.const_f32(1.0)],
                [],
                attrs={"align": 2, "ordering": "monotonic"},
            )
            b_aln.ret()
            self.assertTrue(any(d.severity == "error" for d in py_verify(b_aln.kernel)))
            with self.assertRaises((ValueError, RuntimeError)):
                _shared_ll(serialize(b_aln.kernel), "gfx942", "llvm24")

            # Recipe ABI level 6 derivation for pred="sge" and global_store(ordering)
            from rocke.portable_ir.src import abi as pir_abi
            from rocke.portable_ir.src.kerneldef_to_recipe import kerneldef_to_recipe

            b_sge = IRBuilder("k_wait_sge", capture_loc=False)
            f32_p, e32 = b_sge.param("f", PtrType(I32, "global")), b_sge.param("e", I32)
            b_sge.global_flag_wait_ge(f32_p, b_sge.const_i32(0), e32)
            b_sge.ret()
            for k_abi in (
                next(k for name, k in kernels if name == "global_flag_wait_u64"),
                b_sge.kernel,
            ):
                self.assertEqual(
                    pir_abi.recipe_min_reader(kerneldef_to_recipe(k_abi)), 6
                )

            # Non-bool remote_signal rejected in IRBuilder.comm_put
            b_rs = IRBuilder("bad_rs", capture_loc=False)
            dc, pr, w, o1, o2, nb, q = (
                b_rs.param("dc", I64),
                b_rs.param("p", I32),
                b_rs.param("w", I64),
                b_rs.param("o1", I64),
                b_rs.param("o2", I64),
                b_rs.param("nb", I64),
                b_rs.param("q", I32),
            )
            with self.assertRaises(TypeError):
                b_rs.comm_put(dc, pr, w, o1, w, o2, nb, q, remote_signal="false")

            # CommSpec(write_through=False, enable_put=True) rejected
            from rocke.instances import CommSpec

            with self.assertRaisesRegex(ValueError, "write_through"):
                CommSpec(ranks=4, write_through=False, enable_put=True)

            # compile_kernel rejects COMGR_FRESH_PROCESS_ATTR + device_bitcode
            from rocke.helpers.compile import COMGR_FRESH_PROCESS_ATTR, compile_kernel

            b_fp = IRBuilder("fresh_proc_bc", capture_loc=False)
            b_fp.kernel.attrs[COMGR_FRESH_PROCESS_ATTR] = True
            b_fp.ret()
            with self.assertRaisesRegex(ValueError, "device_bitcode"):
                compile_kernel(
                    b_fp.kernel, arch="gfx942", device_bitcode=[b"BC\xc0\xde"]
                )

            # Python LLVM + Python/C++ HIP reject malformed ordered stores; C++ rejects bad comm.* types.
            for bad_k in (b_vec.kernel, b_aln.kernel):
                os.environ["ROCKE_BACKEND"] = "python"
                with self.assertRaises(ValueError):
                    lower_kernel_to_llvm(bad_k, arch="gfx942", llvm_flavor="llvm24")
                with self.assertRaises(ValueError):
                    lower_kernel_to_hip(bad_k, arch="gfx942")
                with self.assertRaises((ValueError, RuntimeError)):
                    lower_serialized_ir_to_hip(serialize(bad_k), "gfx942")

            b_bad_comm = IRBuilder("bad_comm_quiet", capture_loc=False)
            p1, p2, p3 = (
                b_bad_comm.param("a", I32),
                b_bad_comm.param("b", I32),
                b_bad_comm.param("c", I32),
            )
            b_bad_comm._op("comm.quiet", [p1, p2, p3], [])
            b_bad_comm.ret()
            os.environ["ROCKE_BACKEND"] = "python"
            with self.assertRaises(ValueError):
                lower_kernel_to_llvm(
                    b_bad_comm.kernel, arch="gfx942", llvm_flavor="llvm24"
                )
            with self.assertRaises((ValueError, RuntimeError)):
                _shared_ll(serialize(b_bad_comm.kernel), "gfx942", "llvm24")

            # Row-norm fold uses 64-bit gen_off & workgroup fence
            sp_rms = select_gemm_allreduce_spec(
                1024,
                2048,
                1024,
                ranks=8,
                collective="reduce_scatter",
                fold_epilogue="rmsnorm",
                arch="gfx942",
            )
            rms_ir = lower_kernel_to_llvm(
                build_ordered_fold(sp_rms.fold, arch="gfx942"),
                arch="gfx942",
                llvm_flavor="llvm24",
            )
            self.assertIn("load i64, ptr addrspace(1)", rms_ir)
            self.assertNotIn("mul nsw i64", rms_ir)

            # Pipelined reduce_scatter with fold_epilogue="none" drains via comm_quiet in rs_barrier
            sp_rs_none = select_gemm_allreduce_spec(
                1024,
                2048,
                1024,
                ranks=8,
                collective="reduce_scatter",
                pipelined=True,
                fold_epilogue="none",
                arch="gfx942",
            )
            mod_rs_none = build_gemm_allreduce(sp_rs_none, arch="gfx942")
            rsb_ir = lower_kernel_to_llvm(
                mod_rs_none.companions["rs_barrier"],
                arch="gfx942",
                llvm_flavor="llvm24",
            )
            self.assertIn("cco_sdma_quiet_queue", rsb_ir)

            # Row-norm fold rejects misaligned offsets; standalone fold rejects overlapping regions & bool/float ints
            for ep_kind in ("rmsnorm", "layernorm", "residual_rmsnorm"):
                with self.assertRaisesRegex(ValueError, "aligned"):
                    OrderedFoldSpec(
                        shard_elems=4096,
                        ranks=4,
                        dtype="bf16",
                        vec=4,
                        block_size=256,
                        input_off=4097,
                        recv_off=1052673,
                        epilogue=FoldEpilogueSpec(kind=ep_kind, row_width=1024),
                    )
            with self.assertRaisesRegex(ValueError, "overlaps"):
                OrderedFoldSpec(
                    shard_elems=4096,
                    ranks=4,
                    dtype="bf16",
                    input_off=4096,
                    recv_off=4112,
                )
            with self.assertRaisesRegex(ValueError, "int"):
                OrderedFoldSpec(shard_elems=4096, ranks=4, wait_chunks=True)  # type: ignore[arg-type]

            # AllGatherConsumerHook rejects non-divisible rows_per_owner
            from rocke.instances.common._distributed_sdma_helpers import (
                AllGatherConsumerHook,
            )

            with self.assertRaisesRegex(ValueError, "rows_per_owner"):
                AllGatherConsumerHook(
                    ranks=8, rows_per_owner=1, chunks_per_owner=2, tiles_per_owner=4
                )

            # AllGatherGemmSpec rejects fp64 dtype_a; select_allgather_gemm_spec handles (1536, 4096, 64)
            from rocke.instances.common.gemm_universal import (
                DataSpec,
                TileSpec,
                TraitSpec,
                UniversalGemmSpec,
            )

            fp64_g = UniversalGemmSpec(
                name="ag_fp64",
                tile=TileSpec(64, 64, 16, 2, 2, 1, 16, 16, 4),
                trait=TraitSpec(
                    pipeline="compv4", scheduler="intrawave", epilogue="direct"
                ),
                data=DataSpec("fp64", "fp64", "fp64", "fp64"),
                block_size=256,
            )
            with self.assertRaisesRegex(ValueError, "dtype_a"):
                AllGatherGemmSpec(
                    m=512, n=64, k=16, gemm=fp64_g, ranks=8, chunks_per_owner=1
                )
            ag_ok = select_allgather_gemm_spec(1536, 4096, 64, ranks=8, arch="gfx942")
            self.assertEqual(ag_ok.gemm.tile.tile_m, 64)

        finally:
            if prev_b is None:
                os.environ.pop("ROCKE_BACKEND", None)
            else:
                os.environ["ROCKE_BACKEND"] = prev_b
            if prev_s is None:
                os.environ.pop("ROCKE_CPP_STRICT", None)
            else:
                os.environ["ROCKE_CPP_STRICT"] = prev_s

    def test_store_ordering_and_native_comm_hook_guards(self) -> None:
        """Verify store_acc_to_global ordering guards and native _comm_hook refusal."""
        import dataclasses

        from rocke.core.backend import (
            block_scale_gemm_spec_to_dict,
            lower_block_scale_gemm,
            universal_gemm_spec_to_dict,
        )
        from rocke.core.ir import F32, IRBuilder, PtrType
        from rocke.helpers.mfma_gemm_inner import (
            MfmaAtom,
            decode_mfma_lanes,
            store_acc_to_global,
        )
        from rocke.instances.common._distributed_sdma_helpers import SdmaProducerHook
        from rocke.instances.common.block_scale_gemm import BlockScaleGemmSpec
        from rocke.instances.common.gemm_universal import (
            DataSpec,
            TileSpec,
            TraitSpec,
            UniversalGemmSpec,
        )

        atom = MfmaAtom.fp8_16x16x32()
        b = IRBuilder("test_store_ord_guard", capture_loc=False)
        c_p = b.param("C", PtrType(F32, "global"))
        lane = b.thread_id_x()
        ld = decode_mfma_lanes(b, atom, lane)
        acc = b.vec_pack([b.const_f32(0.0)] * atom.c_per_lane, F32)
        with self.assertRaisesRegex(ValueError, "epilogue"):
            store_acc_to_global(
                b,
                C=c_p,
                atom=atom,
                lane_decode=ld,
                m_tile_base=b.const_i32(0),
                n_tile_base=b.const_i32(0),
                acc=acc,
                N=16,
                out_dtype="f32",
                store_ordering="monotonic",
                epilogue=lambda *args: None,
            )
        with self.assertRaisesRegex(ValueError, "atomic_add"):
            store_acc_to_global(
                b,
                C=c_p,
                atom=atom,
                lane_decode=ld,
                m_tile_base=b.const_i32(0),
                n_tile_base=b.const_i32(0),
                acc=acc,
                N=16,
                out_dtype="f32",
                atomic_add=True,
                store_ordering="monotonic",
            )

        hook = SdmaProducerHook(
            ranks=4,
            rows_per_owner=1,
            chunks_per_owner=1,
            tiles_per_chunk=1,
            m_tiles=4,
            input_off=4096,
            recv_off=16384,
            slice_bytes=4096,
        )
        u_hooked = dataclasses.replace(
            UniversalGemmSpec(
                name="hooked_u",
                tile=TileSpec(64, 64, 16, 2, 2, 1, 16, 16, 16),
                trait=TraitSpec(pipeline="compv4", epilogue="direct"),
                data=DataSpec("bf16", "bf16", "bf16", "fp32"),
            )
        )
        object.__setattr__(u_hooked, "_comm_hook", hook)
        with self.assertRaises(NotImplementedError):
            universal_gemm_spec_to_dict(u_hooked)

        bs_hooked = BlockScaleGemmSpec(
            name="hooked_bs", M=128, N=128, K=128, quant_mode="abquant"
        )
        object.__setattr__(bs_hooked, "_comm_hook", hook)
        with self.assertRaises(NotImplementedError):
            block_scale_gemm_spec_to_dict(bs_hooked)
        py_res = lower_block_scale_gemm(bs_hooked, arch="gfx942", backend="python")
        self.assertIn("cco_sdma_put", py_res.llvm_text)

    def test_routed_and_standalone_collective_portfolio_fallback(self) -> None:
        """Non-rank-major AG->GEMM and standalone collectives fall back to native-reference."""
        from rocke.dispatch.families import distributed as d
        from rocke.helpers.distributed import Exchange, Machine, Tile
        from rocke.helpers.fusion_ir import build_graph

        nodes = (0, 0, 0, 0)
        ag_g = d.allgather_gemm_graph(512, 1024, 512, ranks=4)
        ag_sz, ag_bd = d.default_allgather_gemm_bindings(512, 1024, 512, nodes)
        rot = {
            Tile("A_local", src, ()): [(dst, ((src + 1) % 4,)) for dst in range(4)]
            for src in range(4)
        }
        ag_op = next(o for o in ag_g.topological_ops() if o.kind == "all_gather")
        pp_rot = d.compile_portfolio(
            ag_g,
            ag_sz,
            {ag_op.name: Exchange(rot)},
            Machine(nodes),
            bindings=ag_bd,
            providers={"sdma_available": True, "uncached_window": True},
            arch="gfx942",
            calibrate=lambda c: {c[-1]: 1, c[0]: 10},
        )
        self.assertEqual(pp_rot.chosen_backend, "native-reference")
        self.assertIsNone(pp_rot.selected_spec)
        self.assertIsNotNone(pp_rot.fallback_reason)

        # Standalone gather-only graph (no GEMM) must NOT select rccl-ag-gemm
        only_ag = build_graph(
            inputs=("A_local",),
            outputs=("A_full",),
            tensors=[ag_g.tensors["A_local"], ag_g.tensors["A_full"]],
            ops=[ag_op],
        )
        one_sz = {t: n for t, n in ag_sz.items() if t.tensor == "A_local"}
        pp_only = d.compile_portfolio(
            only_ag,
            one_sz,
            {},
            Machine(nodes),
            providers={"sdma_available": True, "uncached_window": True},
            arch="gfx942",
            factories={
                "native-reference": lambda: [1, 2, 3, 4],
                d.NATIVE_AG_GEMM: lambda: [2, 4, 6, 8],
            },
        )
        self.assertEqual(pp_only.chosen_backend, "native-reference")
        self.assertIsNone(pp_only.selected_spec)
        self.assertEqual(pp_only(), [1, 2, 3, 4])

        pp_ref_only = d.compile_portfolio(
            only_ag,
            one_sz,
            {},
            Machine(nodes),
            providers={"sdma_available": True, "uncached_window": True},
            arch="gfx942",
            factories={"native-reference": lambda: "ok"},
        )
        self.assertEqual(pp_ref_only(), "ok")

        # Unsupported AllReduce -> pointwise graph selects native-reference in both placements
        from rocke.helpers.distributed import Reduction
        from rocke.helpers.fusion_ir import FusionOp, FusionTensor

        ar_pw = build_graph(
            inputs=("X",),
            outputs=("Y",),
            tensors=[FusionTensor(n, (8, 8), "bf16") for n in ("X", "S", "Y")],
            ops=[
                FusionOp(
                    "sum",
                    "all_reduce",
                    ("X",),
                    ("S",),
                    {"reduction_reference": "trace"},
                ),
                FusionOp("double", "pointwise_same_layout", ("S",), ("Y",), {}),
            ],
        )
        ar_sz = {Tile("X", r, (0,)): 128 for r in range(4)}
        ar_bd = {"trace": Reduction({(0,): (((0, 1), 2), 3)}, {(0,): 0})}
        for placement in ("ordinary", "registered"):
            pp_ar = d.compile_portfolio(
                ar_pw,
                ar_sz,
                {},
                Machine(nodes),
                bindings=ar_bd,
                arch="gfx942",
                output_placement=placement,
                providers={"sdma_available": True, "uncached_window": True},
                factories={"native-reference": lambda: [20] * 4},
            )
            self.assertEqual(pp_ar.chosen_backend, "native-reference")
            self.assertEqual(pp_ar(), [20] * 4)

        # Side-effecting AllReduce on canonical GEMM->AR graph honors original reference
        se_src = d.gemm_allreduce_graph((256, 128, 128))
        se_sz, se_bd = d.default_gemm_allreduce_bindings(
            (256, 128, 128), nodes, ar_bd["trace"]
        )
        se_g = build_graph(
            tensors=list(se_src.tensors.values()),
            inputs=se_src.inputs,
            outputs=se_src.outputs,
            ops=[
                FusionOp(
                    o.name,
                    o.kind,
                    o.inputs,
                    o.outputs,
                    o.attrs,
                    side_effects=(o.kind == "all_reduce"),
                )
                for o in se_src.topological_ops()
            ],
        )
        for placement in ("ordinary", "registered"):
            pp_se = d.compile_portfolio(
                se_g,
                se_sz,
                {},
                Machine(nodes),
                bindings=se_bd,
                arch="gfx942",
                output_placement=placement,
                providers={"sdma_available": True, "uncached_window": True},
                factories={"native-reference": lambda: "effect"},
            )
            self.assertEqual(pp_se.chosen_backend, "native-reference")
            self.assertEqual(pp_se(), "effect")

    def test_composite_gemm_allreduce_layout_geometry_and_chunk_guards(self) -> None:
        """GemmAllReduceSpec rejects aliased/unaligned FP8 slots, producer geometry mismatch, and wait_chunks skew."""
        from dataclasses import replace

        from rocke.instances import make_window_layout, select_gemm_allreduce_spec

        s_fp8 = select_gemm_allreduce_spec(
            2048, 1024, 512, ranks=4, arch="gfx942", gather_wire_dtype="fp8"
        )
        # Undersized FP8 slot
        with self.assertRaisesRegex(ValueError, "fp8"):
            replace(
                s_fp8,
                layout=replace(
                    s_fp8.layout,
                    fp8_slot_bytes=16,
                    fp8_scale_rel_off=16,
                    window_bytes=s_fp8.layout.fp8_gather_off + 64,
                ),
            )
        # FP8 payload starting inside control header (offset 0)
        with self.assertRaisesRegex(ValueError, "fp8_gather_off"):
            replace(s_fp8, layout=replace(s_fp8.layout, fp8_gather_off=0))
        # Unaligned per-peer FP8 slot stride
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            replace(
                s_fp8,
                layout=replace(
                    s_fp8.layout,
                    fp8_slot_bytes=s_fp8.layout.fp8_slot_bytes + 1,
                    window_bytes=s_fp8.layout.window_bytes + 4,
                ),
            )

        s_nat = select_gemm_allreduce_spec(2048, 1024, 512, ranks=4, arch="gfx942")
        tiny = make_window_layout(
            16384, ranks=4, output_total_bytes=s_nat.layout.total_bytes
        )
        with self.assertRaisesRegex(ValueError, "slice_bytes"):
            replace(s_nat, layout=tiny)
        # Plain fallback producer geometry exceeding window input region
        with self.assertRaisesRegex(ValueError, "gemm_plain"):
            replace(
                s_nat, gemm_plain=replace(s_nat.gemm_plain, m=s_nat.gemm_plain.m * 2)
            )

        # Pipelined producer chunks vs fold wait_chunks / signal_stride mismatch
        s_pipe = select_gemm_allreduce_spec(
            4096, 4096, 2048, ranks=4, arch="gfx942", pipelined=True
        )
        self.assertGreater(s_pipe.gemm_fused.comm.chunks_per_owner, 1)
        with self.assertRaisesRegex(ValueError, "wait_chunks"):
            replace(s_pipe, fold=replace(s_pipe.fold, wait_chunks=1))
        with self.assertRaisesRegex(ValueError, "enable_put"):
            replace(
                s_pipe,
                gemm_fused=replace(
                    s_pipe.gemm_fused,
                    comm=replace(s_pipe.gemm_fused.comm, enable_put=False),
                ),
            )
        # Distinct kernel names for distinct gather/fold ABIs & strict int validation
        from rocke.instances import CommSpec, TransportSpec, build_gemm_allreduce

        m_nat = build_gemm_allreduce(s_nat, arch="gfx942")
        m_pipe = build_gemm_allreduce(s_pipe, arch="gfx942")
        self.assertEqual(m_nat.companions["gather"].name, "rocke_sdma_gather")
        self.assertEqual(m_pipe.companions["gather"].name, "rocke_sdma_gather_rsig")
        self.assertEqual(m_nat.companions["fold"].name, "rocke_gen_fold")
        self.assertEqual(m_pipe.companions["fold"].name, "rocke_gen_fold_rsig")
        self.assertNotIn(
            "win_handle", [p.name for p in m_pipe.companions["fold"].params]
        )
        with self.assertRaisesRegex(ValueError, "int"):
            TransportSpec("gather", s_nat.layout, queue=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "int"):
            TransportSpec("gather", s_nat.layout, signal_stride=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "int"):
            CommSpec(ranks=8.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "int"):
            CommSpec(chunks_per_owner=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "int"):
            CommSpec(counter_stride=2.5)  # type: ignore[arg-type]
        # WindowLayout rejects misaligned input_off/recv_off
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            replace(s_nat.layout, input_off=4097)
        # Non-JSON-serializable op.attrs (e.g. np.float32) marks portfolio uncacheable without crashing
        import numpy as np
        from rocke.dispatch.families import distributed as d
        from rocke.helpers.distributed import Machine, Reduction
        from rocke.helpers.fusion_ir import FusionOp, build_graph

        ar_g = d.gemm_allreduce_graph((256, 128, 128))
        ar_sz, ar_bd = d.default_gemm_allreduce_bindings(
            (256, 128, 128),
            (0, 0, 0, 0),
            Reduction({(0,): (((0, 1), 2), 3)}, {(0,): 0}, True),
        )
        np_g = build_graph(
            tensors=list(ar_g.tensors.values()),
            inputs=ar_g.inputs,
            outputs=ar_g.outputs,
            ops=[
                FusionOp(
                    o.name,
                    o.kind,
                    o.inputs,
                    o.outputs,
                    {**o.attrs, "eps": np.float32(1e-5)},
                )
                for o in ar_g.topological_ops()
            ],
        )
        pp_np = d.compile_portfolio(
            np_g,
            ar_sz,
            {},
            Machine((0, 0, 0, 0)),
            bindings=ar_bd,
            arch="gfx942",
            providers={"sdma_available": False},
            factories={
                "native-reference": lambda: "ok",
                d.NATIVE_REGISTERED: lambda: "ok",
            },
        )
        self.assertEqual(pp_np(), "ok")
        for dt in ("fp32", "int8", "fp8"):
            s_dt = select_gemm_allreduce_spec(
                2048, 1024, 512, ranks=4, dtype=dt, arch="gfx942"
            )
            with self.assertRaisesRegex(ValueError, "wsp3"):
                replace(
                    s_dt.gemm_plain,
                    gemm=replace(
                        s_dt.gemm_plain.gemm,
                        trait=replace(s_dt.gemm_plain.gemm.trait, pipeline="wsp3"),
                    ),
                )

    def test_allgather_launch_order_sig_cursor_and_seq_ack_protocol(self) -> None:
        """AllGather exposes launch orders, communicator-scoped sig_cursor, queue_id, and seq_ack."""
        from dataclasses import replace

        from rocke.instances import (
            ALLGATHER_PIPELINED_LAUNCH_ORDER,
            ALLGATHER_SEQUENTIAL_LAUNCH_ORDER,
            TransportSpec,
            build_allgather_gemm,
            build_transport,
            select_allgather_gemm_spec,
        )

        ag_sp = select_allgather_gemm_spec(2048, 256, 128, ranks=4, arch="gfx942")
        self.assertEqual(ag_sp.pipelined_launch_order, ALLGATHER_PIPELINED_LAUNCH_ORDER)
        self.assertEqual(
            ag_sp.sequential_launch_order, ALLGATHER_SEQUENTIAL_LAUNCH_ORDER
        )
        self.assertEqual(
            ag_sp.sequential_launch_order, ("seq_gather", "plain_gemm", "seq_ack")
        )
        with self.assertRaisesRegex(ValueError, "queue_id"):
            replace(ag_sp, queue_id=-1)
        with self.assertRaisesRegex(ValueError, "queue_id"):
            replace(ag_sp, queue_id=True)  # type: ignore[arg-type]

        ag_mod = build_allgather_gemm(ag_sp, arch="gfx942")
        self.assertIn("seq_ack", ag_mod.companions)
        push_params = [p.name for p in ag_mod.companions["ag_push"].params]
        self.assertEqual(push_params, ["dev_comm", "window", "rank", "sig_cursor"])

        seq_ir = lower_kernel_to_llvm(
            ag_mod.companions["seq_gather"], arch="gfx942", llvm_flavor="llvm24"
        )
        ack_ir = lower_kernel_to_llvm(
            ag_mod.companions["seq_ack"], arch="gfx942", llvm_flavor="llvm24"
        )
        self.assertIn(f"i64 {ag_sp.layout.ag_ack_off}", seq_ir)
        self.assertIn(f"i64 {ag_sp.layout.ag_gen_off}", seq_ir)
        self.assertIn(f"i64 {ag_sp.layout.ag_ack_off}", ack_ir)
        self.assertIn(f"i64 {ag_sp.layout.ag_gen_off}", ack_ir)

        # Custom queue_id propagates to push, consumer wait, and seq_gather
        ag_q1 = build_allgather_gemm(replace(ag_sp, queue_id=1), arch="gfx942")
        push_q1_ir = lower_kernel_to_llvm(
            ag_q1.companions["ag_push"], arch="gfx942", llvm_flavor="llvm24"
        )
        pipe_q1_ir = lower_kernel_to_llvm(
            ag_q1.primary, arch="gfx942", llvm_flavor="llvm24"
        )
        self.assertIn("cco_sdma_quiet_queue(i64 %dev_comm, i32 %", push_q1_ir)
        self.assertIn(", i32 1)", push_q1_ir)
        self.assertIn("cco_sdma_wait_signal(", pipe_q1_ir)
        self.assertIn(", i32 1, i64 ", pipe_q1_ir)
        # Standalone remote-signalled transport shares communicator sig_cursor[queue]
        rsig_tr = build_transport(
            TransportSpec("gather", ag_sp.layout, queue=1, remote_signal=True),
            arch="gfx942",
        )
        self.assertEqual(
            [p.name for p in rsig_tr.params],
            ["dev_comm", "window", "rank", "sig_cursor"],
        )
        # Pipelined ReduceScatter fold and rs_barrier share communicator sig_cursor
        rs_pipe = select_gemm_allreduce_spec(
            4096,
            4096,
            2048,
            ranks=4,
            arch="gfx942",
            pipelined=True,
            collective="reduce_scatter",
        )
        rs_mod = build_gemm_allreduce(rs_pipe, arch="gfx942")
        self.assertEqual(rs_mod.companions["fold"].params[-1].name, "sig_cursor")
        self.assertEqual(
            [p.name for p in rs_mod.companions["rs_barrier"].params],
            ["dev_comm", "window", "rank", "sig_cursor"],
        )

    def test_comm_spec_and_hook_remote_signal_bool_validation(self) -> None:
        """Non-bool remote_signal is rejected regardless of chunks_per_owner."""
        from dataclasses import replace

        from rocke.instances import select_gemm_allreduce_spec
        from rocke.instances.common._distributed_sdma_helpers import SdmaProducerHook

        s_nat = select_gemm_allreduce_spec(2048, 1024, 512, ranks=4, arch="gfx942")
        for ch in (1, 2):
            with self.assertRaises(TypeError):
                replace(
                    s_nat.gemm_fused.comm, chunks_per_owner=ch, remote_signal="false"  # type: ignore[arg-type]
                )
            with self.assertRaises(TypeError):
                SdmaProducerHook(
                    ranks=4,
                    rows_per_owner=4,
                    tiles_per_chunk=4,
                    m_tiles=16,
                    chunks_per_owner=ch,
                    input_off=4096,
                    recv_off=131072,
                    slice_bytes=4096,
                    counter_stride=8,
                    remote_signal="false",  # type: ignore[arg-type]
                )


if __name__ == "__main__":
    unittest.main()
