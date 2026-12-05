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
        _rw, info = rewrite_allreduce_to_reducescatter(g_shared_aux, ranks=4)
        self.assertFalse(info["rewritten"])
        self.assertIn("shared", info["reason"])

        # 3. Private AllReduce -> Residual+RMSNorm rewrites & auto-builds SP KernelModule
        g_priv = gemm_allreduce_rmsnorm_graph(shape, public_ar=False)
        rw_ok, info_ok = rewrite_allreduce_to_reducescatter(g_priv, ranks=4)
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
        opt_multi, info_multi = optimize_distributed_graph(g_multi, ranks=4)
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
        opt_rs_ag, info_rs_ag = optimize_distributed_graph(g_rs_ag, ranks=4)
        self.assertTrue(info_rs_ag["rewritten"])
        self.assertEqual(
            [op.kind for op in opt_rs_ag.topological_ops()],
            ["reduce_scatter", "rocke_kernel"],
        )
        self.assertEqual(opt_rs_ag.tensors["Z"].shape, (1024, 4096))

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
            arch="gfx950",
        )
        self.assertTrue(c_op.spec_summary["rewrite"]["rewritten"])
        self.assertFalse(c_op.spec_summary["super_fused"])
        self.assertEqual(c_op.selected_spec.fold.epilogue.kind, "none")

    def test_comgr_device_bitcode_linking_stub(self) -> None:
        from rocke.runtime import comgr as comgr_impl

        try:
            comgr_impl._resolve_lib()
        except comgr_impl.ComgrError as exc:
            self.skipTest(f"COMGR not loadable: {str(exc)[:120]}")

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
        """All 29 representative distributed kernels match committed IR SHA-256 across llvm20/22/23/24."""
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
        from dataclasses import replace

        fold_custom = replace(sp_spec.fold, signal_stride=7)
        ll = lower_kernel_to_llvm(
            build_ordered_fold(fold_custom, arch="gfx942"),
            arch="gfx942",
            llvm_flavor="llvm24",
        )
        self.assertIn("mul nsw i64", ll)
        self.assertIn(", 7", ll)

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
            ranks=8, rows_per_owner=4, chunks_per_owner=2, gen_off=512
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
        bad_fp8 = dataclasses.replace(
            fp8_base,
            fold=dataclasses.replace(fp8_base.fold, unroll=1, wait_chunks=256),
        )
        with self.assertRaisesRegex(ValueError, "divisible by wait_chunks"):
            build_gemm_allreduce(bad_fp8, arch="gfx942")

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


if __name__ == "__main__":
    unittest.main()
