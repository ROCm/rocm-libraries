#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the golden vectors the native batchnorm AOT engine tests compare with.

One tool for every batchnorm engine (``hipkernel:Gfx950BatchnormInferAot``,
``hipkernel:Gfx950BatchnormFwdTrainAot``, ``hipkernel:Gfx950BatchnormBwdAot``); ``--op`` and the
architecture the ``--instances`` lists name pick the engine. The native pack ports the launch plan of the rocKE adapter
(``builders/common/batchnorm.py``, ``batchnorm_aot_plan``). This tool runs the adapter over
an engine's shipped catalog (``configs/<arch>_batchnorm_<op>_aot_<dtype>.instances.json``) and a
fixed, seeded set of problems, and writes, for the C++ tests:

* every catalog instance's KMD metadata, as the descriptor states it;
* the problems (a sample of the corpus, seeded odd shapes and the contract's refusals), each with
  the problem-level refusal reason ("" when none), the instances of its dtype that serve it and one
  digest folding the digest (``BatchnormAotPlan.digest``) of each one's plan, a digest folding the
  scores (``batchnorm_aot_default_scores``, the static default order) of the served ones as IEEE
  doubles and the index of the instance that scores highest;
* the helper kernels of every primary instance, by label, in launch order;
* the kernel argument order of every kernel kind (``ARG_ORDER``);
* a few plans in full (``BatchnormAotPlan.serialize``), one of each kind, so a mismatch can be
  read rather than only detected.

Read-once kernels are planned with a fixed co-resident capacity (:data:`RO_CAPACITY`).

Regenerate after a catalog or adapter change::

    PACKS="$PROVIDER"/src/tests/engines/kernel_ingestor_engine/packs
    python tools/make_bn_aot_test_vectors.py --rocke-root "$ROCKE" --op infer \\
        --instances configs/gfx950_batchnorm_infer_aot_{fp16,bf16,fp32}.instances.json \\
        --output "$PACKS"/Gfx950BatchnormInferTestVectors.hpp
"""

from __future__ import annotations

import argparse
import random
import struct
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import make_bn_aot_config as _cfg  # noqa: E402

_SEED = 950
#: Co-resident CTA capacity every read-once plan assumes.
RO_CAPACITY = 2048
#: ``ProblemValues``: op, layout, n, c, h, w, dtype, out_dtype, stat_form, running, saved.
_OP_CODES = {"infer": 0, "fwd_train": 1, "bwd": 2}
_LAYOUT_CODES = {"NCHW": 0, "NHWC": 1}
_DTYPE_CODES = {"fp16": 0, "bf16": 1, "fp32": 2}
_OUT_CODES = {"same": 0, "fp32": 1}
_STAT_CODES = {"var_eps": 0, "inv_var": 1}

#: A stratified sample of the batchnorm corpus per operation (layout, n, c, h, w, dtype): eight
#: rows per (layout, dtype) group at even quantiles of the element count, spatial extents folded
#: into (h, w).
_CORPUS = {
    "infer": [
        ("NCHW", 1, 80, 1, 200, "bf16"),
        ("NCHW", 1, 80, 1, 400, "bf16"),
        ("NCHW", 16, 80, 1, 200, "bf16"),
        ("NCHW", 16, 80, 1, 400, "bf16"),
        ("NCHW", 2, 3, 1, 1, "fp16"),
        ("NCHW", 1, 512, 14, 7, "fp16"),
        ("NCHW", 1, 1024, 28, 7, "fp16"),
        ("NCHW", 1, 256, 56, 56, "fp16"),
        ("NCHW", 1, 128, 128, 128, "fp16"),
        ("NCHW", 1, 230, 896, 28, "fp16"),
        ("NCHW", 1, 64, 512, 512, "fp16"),
        ("NCHW", 8, 2048, 128, 128, "fp16"),
        ("NCHW", 2, 3, 1, 1, "fp32"),
        ("NCHW", 1, 2048, 20, 20, "fp32"),
        ("NCHW", 8, 512, 20, 20, "fp32"),
        ("NCHW", 1, 512, 80, 80, "fp32"),
        ("NCHW", 8, 2048, 20, 20, "fp32"),
        ("NCHW", 8, 512, 50, 50, "fp32"),
        ("NCHW", 8, 512, 80, 80, "fp32"),
        ("NCHW", 8, 64, 400, 400, "fp32"),
        ("NHWC", 1, 256, 12, 12, "fp16"),
        ("NHWC", 4, 3, 112, 112, "fp16"),
        ("NHWC", 1, 512, 24, 24, "fp16"),
        ("NHWC", 1, 192, 60, 60, "fp16"),
        ("NHWC", 64, 256, 15, 15, "fp16"),
        ("NHWC", 64, 64, 60, 60, "fp16"),
        ("NHWC", 64, 256, 48, 48, "fp16"),
        ("NHWC", 64, 192, 120, 120, "fp16"),
        ("NHWC", 1, 256, 12, 12, "fp32"),
        ("NHWC", 1, 64, 48, 48, "fp32"),
        ("NHWC", 128, 33, 7, 7, "fp32"),
        ("NHWC", 1, 192, 48, 48, "fp32"),
        ("NHWC", 64, 256, 12, 12, "fp32"),
        ("NHWC", 64, 256, 24, 24, "fp32"),
        ("NHWC", 64, 768, 24, 24, "fp32"),
        ("NHWC", 64, 192, 120, 120, "fp32"),
    ],
    "fwd_train": [
        ("NCHW", 16, 80, 1, 200, "bf16"),
        ("NCHW", 16, 80, 1, 400, "bf16"),
        ("NCHW", 32, 80, 1, 200, "bf16"),
        ("NCHW", 32, 80, 1, 400, "bf16"),
        ("NCHW", 2, 3, 1, 1, "fp16"),
        ("NCHW", 8, 64, 28, 28, "fp16"),
        ("NCHW", 16, 240, 16, 16, "fp16"),
        ("NCHW", 128, 320, 8, 8, "fp16"),
        ("NCHW", 128, 184, 16, 16, "fp16"),
        ("NCHW", 128, 2048, 7, 7, "fp16"),
        ("NCHW", 16, 512, 65, 65, "fp16"),
        ("NCHW", 16, 2048, 128, 128, "fp16"),
        ("NCHW", 8, 64, 8, 8, "fp16"),
        ("NCHW", 8, 64, 8, 8, "bf16"),
        ("NCHW", 4, 32, 5, 5, "fp16"),
        ("NCHW", 4, 32, 5, 5, "bf16"),
        ("NCHW", 2, 32, 9, 9, "bf16"),
        ("NCHW", 8, 32, 4, 4, "fp32"),
        ("NCHW", 64, 96, 27, 27, "fp16"),
        ("NCHW", 64, 128, 14, 14, "bf16"),
        ("NCHW", 32, 64, 56, 56, "fp16"),
        ("NCHW", 64, 64, 13, 13, "fp16"),
        ("NCHW", 128, 96, 7, 7, "bf16"),
        ("NCHW", 16, 64, 35, 35, "fp16"),
        ("NCHW", 64, 128, 13, 13, "fp32"),
        ("NCHW", 16, 64, 28, 28, "fp32"),
        ("NCHW", 2, 3, 1, 1, "fp32"),
        ("NCHW", 2, 2048, 20, 20, "fp32"),
        ("NCHW", 16, 512, 20, 20, "fp32"),
        ("NCHW", 2, 512, 80, 80, "fp32"),
        ("NCHW", 2, 256, 160, 160, "fp32"),
        ("NCHW", 2, 64, 400, 400, "fp32"),
        ("NCHW", 16, 512, 80, 80, "fp32"),
        ("NCHW", 16, 64, 400, 400, "fp32"),
        ("NHWC", 16, 5, 28, 28, "fp16"),
        ("NHWC", 16, 128, 30, 30, "fp16"),
        ("NHWC", 16, 1280, 15, 15, "fp16"),
        ("NHWC", 16, 256, 48, 48, "fp16"),
        ("NHWC", 128, 960, 12, 12, "fp16"),
        ("NHWC", 128, 256, 30, 30, "fp16"),
        ("NHWC", 128, 256, 48, 48, "fp16"),
        ("NHWC", 128, 192, 120, 120, "fp16"),
        ("NHWC", 16, 5, 28, 28, "fp32"),
        ("NHWC", 32, 63, 14, 14, "fp32"),
        ("NHWC", 16, 64, 48, 48, "fp32"),
        ("NHWC", 16, 192, 48, 48, "fp32"),
        ("NHWC", 128, 160, 24, 24, "fp32"),
        ("NHWC", 128, 1280, 12, 12, "fp32"),
        ("NHWC", 128, 192, 48, 48, "fp32"),
        ("NHWC", 128, 192, 120, 120, "fp32"),
    ],
    "bwd": [
        ("NCHW", 16, 80, 1, 200, "bf16"),
        ("NCHW", 16, 80, 1, 400, "bf16"),
        ("NCHW", 32, 80, 1, 200, "bf16"),
        ("NCHW", 32, 80, 1, 400, "bf16"),
        ("NCHW", 2, 3, 1, 1, "fp16"),
        ("NCHW", 8, 64, 28, 28, "fp16"),
        ("NCHW", 16, 240, 16, 16, "fp16"),
        ("NCHW", 128, 320, 8, 8, "fp16"),
        ("NCHW", 128, 184, 16, 16, "fp16"),
        ("NCHW", 128, 2048, 7, 7, "fp16"),
        ("NCHW", 16, 512, 65, 65, "fp16"),
        ("NCHW", 16, 2048, 128, 128, "fp16"),
        ("NCHW", 2, 3, 1, 1, "fp32"),
        ("NCHW", 2, 2048, 20, 20, "fp32"),
        ("NCHW", 16, 512, 20, 20, "fp32"),
        ("NCHW", 2, 512, 80, 80, "fp32"),
        ("NCHW", 2, 256, 160, 160, "fp32"),
        ("NCHW", 2, 64, 400, 400, "fp32"),
        ("NCHW", 16, 512, 80, 80, "fp32"),
        ("NCHW", 16, 64, 400, 400, "fp32"),
        ("NHWC", 16, 5, 28, 28, "fp16"),
        ("NHWC", 16, 128, 30, 30, "fp16"),
        ("NHWC", 16, 1280, 15, 15, "fp16"),
        ("NHWC", 16, 256, 48, 48, "fp16"),
        ("NHWC", 128, 960, 12, 12, "fp16"),
        ("NHWC", 128, 256, 30, 30, "fp16"),
        ("NHWC", 128, 256, 48, 48, "fp16"),
        ("NHWC", 128, 192, 120, 120, "fp16"),
        ("NHWC", 16, 5, 28, 28, "fp32"),
        ("NHWC", 32, 63, 14, 14, "fp32"),
        ("NHWC", 16, 64, 48, 48, "fp32"),
        ("NHWC", 16, 192, 48, 48, "fp32"),
        ("NHWC", 128, 160, 24, 24, "fp32"),
        ("NHWC", 128, 1280, 12, 12, "fp32"),
        ("NHWC", 128, 192, 48, 48, "fp32"),
        ("NHWC", 128, 192, 120, 120, "fp32"),
    ],
}


def namespace(arch: str, op: str) -> str:
    """The C++ namespace of an engine's vectors; a ValueError unless ``(arch, op)`` is one of the
    adapter's engines."""
    if arch not in _cfg.arches() or op not in _cfg.ops():
        raise ValueError(f"no packaged batchnorm engine for arch {arch!r}, op {op!r}")
    return f"{arch}_batchnorm_{op}_test_vectors"


def _problem(**kw):
    from builders.common.batchnorm import BatchnormAotProblem

    return BatchnormAotProblem(**kw)


def _variants(op: str, layout: str, n: int, c: int, h: int, w: int, dtype: str) -> list:
    """The problems one tensor makes: every node form, ``Y`` / ``dY`` same-dtype and (16-bit
    ``X``) f32."""
    outs = ("same",) if dtype == "fp32" else ("same", "fp32")
    forms = {
        "infer": [dict(stat_form="var_eps"), dict(stat_form="inv_var")],
        "fwd_train": [
            dict(running=True, saved=True),
            dict(running=False, saved=True),
            dict(running=False, saved=False),
        ],
        "bwd": [dict(saved=True), dict(saved=False)],
    }[op]
    return [
        _problem(
            op=op, layout=layout, n=n, c=c, h=h, w=w, dtype=dtype, out_dtype=out, **form
        )
        for out in outs
        for form in forms
    ]


def corpus_problems(op: str) -> list:
    out = []
    for layout, n, c, h, w, dtype in _CORPUS[op]:
        out += _variants(op, layout, n, c, h, w, dtype)
    return out


def odd_problems(op: str, count: int = 40) -> list:
    """Seeded odd shapes: batch and channel counts that are not powers of two, tiny and ragged
    spatial extents, every layout and dtype."""
    rng = random.Random(f"{_SEED}-{op}")
    out = []
    for _ in range(count):
        layout = rng.choice(("NCHW", "NHWC"))
        dtype = rng.choice(("fp16", "bf16", "fp32"))
        n = rng.choice((1, 2, 3, 5, 7, 12, 31, 33, 64, 100, 127, 128))
        c = rng.choice((1, 2, 3, 5, 7, 17, 31, 64, 96, 129, 255, 511, 1000, 2047))
        h = rng.choice((1, 1, 3, 5, 7, 9, 13, 14, 28, 33))
        w = rng.choice((1, 3, 5, 7, 9, 14, 17, 28, 33, 56))
        out += _variants(op, layout, n, c, h, w, dtype)[:: rng.choice((1, 2))]
    return out


def refusal_problems(op: str) -> list:
    """Problems the engine contract refuses (the reasons are part of the vectors)."""
    huge = dict(n=2**13, c=2**10, h=2**5, w=2**5)
    rows = [
        _problem(op=op, layout="NCHW", dtype="fp16", **huge),
        _problem(op=op, layout="NHWC", dtype="fp32", **huge),
        _problem(
            op=op, layout="NCHW", n=8, c=64, h=14, w=14, dtype="fp32", out_dtype="fp32"
        ),
        _problem(op=op, layout="NCHW", n=8, c=0, h=14, w=14, dtype="fp16"),
        # The element count past 2**63 (an extent of more than 1e18, so one factor
        # carries over more than one decimal limb) and one whose lowest nine decimal
        # digits start with zeros: the refusal text names it exactly.
        _problem(op=op, layout="NCHW", dtype="fp16", n=2**62, c=3, h=1, w=7),
        _problem(
            op=op, layout="NHWC", dtype="fp32", n=10**9 + 7, c=10**9 + 9, h=1000, w=1
        ),
    ]
    return rows


def edge_problems(op: str) -> list:
    """One value per channel (``N * spatial == 1``): refused by the training forward (no batch
    variance), served by inference and backward."""
    return _variants(op, "NCHW", 1, 64, 1, 1, "fp16") + _variants(
        op, "NHWC", 1, 3, 1, 1, "fp32"
    )


def synthetic_problems(op: str) -> list:
    """The fixed problem set of one engine: corpus sample, seeded odd shapes, one-value-per-channel
    edges and the refusals."""
    return (
        corpus_problems(op)
        + odd_problems(op)
        + edge_problems(op)
        + refusal_problems(op)
    )


def _problem_values(problem) -> list:
    return [
        _OP_CODES[problem.op],
        _LAYOUT_CODES[problem.layout],
        problem.n,
        problem.c,
        problem.h,
        problem.w,
        _DTYPE_CODES[problem.dtype],
        _OUT_CODES[problem.out_dtype],
        _STAT_CODES[problem.stat_form],
        int(problem.running),
        int(problem.saved),
    ]


def _fold(digests) -> int:
    """FNV-1a 64 over ``digests``, each as 8 little-endian bytes (as the plan digest hashes)."""
    h = 0xCBF29CE484222325
    for digest in digests:
        for byte in digest.to_bytes(8, "little"):
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _double_bits(value: float) -> int:
    """The IEEE-754 binary64 pattern of ``value`` as an unsigned word."""
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _cpp_int(value: int) -> str:
    """A 64-bit word as a C++ int64 literal (the plan hashes enter as unsigned words)."""
    value &= 0xFFFFFFFFFFFFFFFF
    if value >= 1 << 63:
        value -= 1 << 64
    if value == -(1 << 63):
        return "INT64_MIN"
    return f"{value}LL"


def _instance_fields(spec) -> str:
    return ";".join(f"{name}={getattr(spec, name)}" for name in _cfg.spec_order())


def _string_fields() -> tuple:
    return tuple(f["name"] for f in _cfg.kmd_fields() if f["type"] == "string")


def render(specs, problems) -> str:
    from builders.common import batchnorm as adapter

    ((arch, op),) = {(spec.ARCH, spec.OP) for spec in specs}
    cpp_namespace = namespace(arch, op)
    by_dtype = {dtype: [s for s in specs if s.dtype == dtype] for dtype in _cfg.DTYPES}
    index_of = {
        (s.dtype, s.label, s.geom_rank): i
        for dtype in by_dtype
        for i, s in enumerate(by_dtype[dtype])
    }
    rows = []
    full = {}
    for index, problem in enumerate(problems):
        served, digests = [], []
        refusal = adapter.problem_refusal(problem, arch)
        scores = adapter.batchnorm_aot_default_scores(
            problem, by_dtype[problem.dtype], max_resident=RO_CAPACITY
        )
        for spec in by_dtype[problem.dtype]:
            plan, _ = adapter.batchnorm_aot_plan(
                spec, problem, max_resident=RO_CAPACITY
            )
            served.append("1" if plan is not None else "0")
            if plan is None:
                continue
            digests.append(plan.digest())
            kind = (
                spec.kernel_family,
                spec.mode,
                spec.role,
                plan.stats_launches > 0,
                bool(plan.memsets),
                plan.launches,
                spec.geom_rank > 0,
            )
            if kind not in full:
                full[kind] = (
                    index,
                    index_of[(spec.dtype, spec.label, spec.geom_rank)],
                    plan.serialize(),
                )
        live = [(sc, i) for i, sc in enumerate(scores) if sc is not None]
        best = max(live, key=lambda p: (p[0], -p[1]))[1] if live else -1
        rows.append(
            (
                index,
                "".join(served),
                digests,
                refusal,
                _fold(_double_bits(sc) for sc, _ in live),
                best,
            )
        )

    string_fields = _string_fields()
    out = [
        "// Copyright © Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier:  MIT",
        "",
        "#pragma once",
        "",
        "// clang-format off",
        "// GENERATED test data, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/",
        "// make_bn_aot_test_vectors.py. The shipped catalog's KMD metadata, and the launch",
        "// plans of the rocKE adapter rocke/library/builders/common/batchnorm.py",
        "// (batchnorm_aot_plan) on a fixed problem set.",
        "",
        "#include <array>",
        "#include <cstdint>",
        "#include <vector>",
        "",
        f"namespace hip_kernel_provider::kernel_ingestor_engine::{cpp_namespace}",
        "{",
        "",
        "/// Op, layout, N, C, H, W, dtype, out_dtype, stat_form, running, saved (the codes of",
        "/// OP_NAMES, LAYOUT_NAMES, DTYPE_NAMES, OUT_NAMES, STAT_NAMES).",
        "using ProblemValues = std::array<int64_t, 11>;",
        "",
        'inline constexpr std::array<const char*, 3> OP_NAMES{"infer", "fwd_train", "bwd"};',
        'inline constexpr std::array<const char*, 2> LAYOUT_NAMES{"NCHW", "NHWC"};',
        'inline constexpr std::array<const char*, 3> DTYPE_NAMES{"fp16", "bf16", "fp32"};',
        'inline constexpr std::array<const char*, 2> OUT_NAMES{"same", "fp32"};',
        'inline constexpr std::array<const char*, 2> STAT_NAMES{"var_eps", "inv_var"};',
        "",
        "/// The co-resident CTA capacity every read-once plan below assumes.",
        f"inline constexpr int64_t RO_CAPACITY = {RO_CAPACITY};",
        "",
        "/// One catalog instance: its dtype, its rocKE kernel label and its KMD fields as",
        "/// name=value;... in KMD order.",
        "struct CatalogInstance",
        "{",
        "    const char* dtype;",
        "    const char* label;",
        "    const char* fields;",
        "};",
        "",
        "/// The KMD fields that hold strings; every other one is an int.",
        "inline constexpr std::array<const char*, "
        + str(len(string_fields))
        + "> STRING_FIELDS{"
        + ", ".join(f'"{f}"' for f in string_fields)
        + "};",
        "",
        "inline const std::vector<CatalogInstance>& catalogInstances()",
        "{",
        "    static const std::vector<CatalogInstance> s_instances{",
    ]
    for spec in specs:
        out.append(
            f'        {{"{spec.dtype}", "{spec.label}", "{_instance_fields(spec)}"}},'
        )
    out += [
        "    };",
        "    return s_instances;",
        "}",
        "",
        "/// The helper kernels a primary instance's plans launch, by label, in launch order",
        "/// (statistics pre-pass kernels, then reduce halves); instance is the index into",
        "/// catalogInstances() order of the instance's own dtype.",
        "struct HelperRow",
        "{",
        "    const char* dtype;",
        "    size_t instance;",
        "    const char* helpers;",
        "};",
        "",
        "inline const std::vector<HelperRow>& helperRows()",
        "{",
        "    static const std::vector<HelperRow> s_rows{",
    ]
    for dtype in _cfg.DTYPES:
        for i, spec in enumerate(by_dtype[dtype]):
            if spec.helper:
                continue
            helpers = ";".join(h.label for h in adapter.helper_specs(spec))
            if helpers:
                out.append(f'        {{"{dtype}", {i}, "{helpers}"}},')
    out += [
        "    };",
        "    return s_rows;",
        "}",
        "",
        "/// The kernel arguments of a kernel kind, in ABI order.",
        "struct ArgOrderRow",
        "{",
        "    const char* kernelFamily;",
        "    const char* mode;",
        "    const char* role;",
        "    const char* args;",
        "};",
        "",
        "inline const std::vector<ArgOrderRow>& argOrderRows()",
        "{",
        "    static const std::vector<ArgOrderRow> s_rows{",
    ]
    for (family, mode, role), names in sorted(adapter.ARG_ORDER.items()):
        out.append(f'        {{"{family}", "{mode}", "{role}", "{";".join(names)}"}},')
    out += [
        "    };",
        "    return s_rows;",
        "}",
        "",
        "/// One problem; refusal is the contract's reason (empty when the problem is within it);",
        "/// served has one character per catalogInstances() entry of its dtype, in catalog",
        "/// order ('1' served), and digest folds the plan digest of each served one, in that",
        "/// order, with FNV-1a 64 (each as 8 little-endian bytes). scoreDigest folds, the same way, the",
        "/// bit pattern of the static-default-order score of each served instance and best is the",
        "/// catalog index of the highest score (the first of equal ones), -1 when none serves.",
        "struct ServedRow",
        "{",
        "    ProblemValues problem;",
        "    const char* refusal;",
        "    const char* served;",
        "    uint64_t digest;",
        "    uint64_t scoreDigest;",
        "    int64_t best;",
        "};",
        "",
        "inline const std::vector<ServedRow>& servedMatrix()",
        "{",
        "    static const std::vector<ServedRow> s_rows{",
    ]
    for index, served, digests, refusal, score_digest, best in rows:
        values = ", ".join(str(v) for v in _problem_values(problems[index]))
        reason = refusal.replace("\\", "\\\\").replace('"', '\\"')
        out.append(
            f'        {{{{{values}}}, "{reason}", "{served}", {_fold(digests)}ULL, '
            f"{score_digest}ULL, {best}}},"
        )
    out += [
        "    };",
        "    return s_rows;",
        "}",
        "",
        "/// A plan in full (BatchnormAotPlan.serialize): servedMatrix()[row] with the instance-th",
        "/// catalog instance of the row's dtype.",
        "struct FullPlan",
        "{",
        "    size_t row;",
        "    size_t instance;",
        "    std::vector<int64_t> serialized;",
        "};",
        "",
        "inline const std::vector<FullPlan>& fullPlans()",
        "{",
        "    static const std::vector<FullPlan> s_plans{",
    ]
    for kind in sorted(full, key=repr):
        row, instance, serialized = full[kind]
        values = ", ".join(_cpp_int(v) for v in serialized)
        out.append(f"        {{{row}, {instance}, {{{values}}}}},")
    out += [
        "    };",
        "    return s_plans;",
        "}",
        "",
        f"}} // namespace hip_kernel_provider::kernel_ingestor_engine::{cpp_namespace}",
        "",
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rocke-root",
        type=Path,
        default=_cfg.DEFAULT_ROCKE_ROOT,
        help="rocKE tree (platform/, library/); default: the in-repo tree.",
    )
    parser.add_argument("--op", required=True, choices=_cfg.OPS)
    parser.add_argument("--instances", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _cfg._bind_rocke(args.rocke_root)
    specs, seen = [], set()
    arch = None
    for path in args.instances:
        doc = _cfg.read_instance_file(path)
        arch = arch or doc["arch"]
        if (doc["arch"], doc["op"]) != (arch, args.op):
            print(f"{path} is not a {arch} {args.op} list", file=sys.stderr)
            return 1
        for record in doc["instances"]:
            spec, reason = _cfg.instance_spec(arch, args.op, record)
            if spec is None:
                print(f"unsupported instance: {reason}", file=sys.stderr)
                return 1
            if spec.instance_id not in seen:
                seen.add(spec.instance_id)
                specs.append(spec)
    specs.sort(key=lambda s: (_cfg.DTYPES.index(s.dtype), s.label, s.geom_rank))
    problems = synthetic_problems(args.op)
    args.output.write_text(render(specs, problems), encoding="utf-8", newline="")
    print(f"{len(specs)} instances, {len(problems)} problems written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
