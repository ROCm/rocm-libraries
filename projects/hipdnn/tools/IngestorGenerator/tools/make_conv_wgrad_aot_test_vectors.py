#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the golden vectors the native wgrad AOT engine tests compare with.

One header per ``--arch`` (gfx950 by default, gfx1250). The native pack
(``packs/ConvWgradAotGeometry.hpp``) ports the launch plan of the rocKE adapter
(``builders/common/convolution_backward_filter.py``, ``conv_wgrad_aot_plan``). This
tool runs the adapter over the shipped catalog
(``configs/<arch>_conv_wgrad_aot_<dtype>.instances.json``) and a seeded set of
synthetic problems -- including two-stage, grouped-gather and asymmetric-filter
``direct_wgrad_tiled`` cases, the paths this engine adds over the dgrad exemplar --
and writes, for the C++ tests:

* every catalog instance's KMD metadata, as the descriptor states it;
* the problems, and per problem the instances of its dtype that serve it with one
  digest folding the digest (``ConvWgradAotPlan.digest``) of each one's plan;
* a few plans in full (``ConvWgradAotPlan.serialize``), one of each kind, so a
  mismatch can be read rather than only detected;
* each plan ABI's kernel-argument names and kinds
  (``conv_wgrad_aot_step_signature``), which the plan digest does not fold.

Regenerate after a catalog or adapter change, with ``HEADER`` the arch's golden
header (``Gfx950ConvWgradAotTestVectors.hpp`` for gfx950,
``Gfx1250ConvWgradAotTestVectors.hpp`` for gfx1250)::

    PACKS="$PROVIDER"/src/tests/engines/kernel_ingestor_engine/packs
    python tools/make_conv_wgrad_aot_test_vectors.py --arch "$ARCH" --rocke-root "$ROCKE" \\
        --instances configs/"$ARCH"_conv_wgrad_aot_{fp16,bf16}.instances.json \\
        --output "$PACKS/$HEADER"
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import make_conv_wgrad_aot_config as _cfg  # noqa: E402

#: The synthetic problems' seed, per architecture.
_SEEDS = {"gfx950": 950, "gfx1250": 1250}
_NAMESPACE_TEMPLATE = "{arch}_wgrad_test_vectors"


def _problem(**kw):
    from builders.common.convolution_backward_filter import ConvWgradAotProblem

    return ConvWgradAotProblem(**kw)


def _shape(
    n, c, k, hi, wi, y, x, s=1, p=0, d=1, g=1, dtype="fp16", sw=None, pw=None, dw=None
):
    return _problem(
        N=n,
        Hi=hi,
        Wi=wi,
        C=c,
        K=k,
        Y=y,
        X=x,
        sH=s,
        sW=s if sw is None else sw,
        pH=p,
        pW=p if pw is None else pw,
        dH=d,
        dW=d if dw is None else dw,
        groups=g,
        dtype=dtype,
    )


def model_zoo_problems() -> list:
    """The 2-D NHWC wgrad shapes of rocKE's model-zoo case list
    (``benchmarks/common/grouped_conv_shapes/bench_cases_conv_bwd.json``, the
    list ``test_model_zoo_wgrad_shapes_are_served_by_a_catalog_instance``
    reads), in fp16 and bf16; cases with asymmetric padding are left out, as
    there. rocKE must already be bound."""
    import benchmarks.common as bench_common

    path = (
        Path(bench_common.__file__).resolve().parent
        / "grouped_conv_shapes/bench_cases_conv_bwd.json"
    )
    rows = []
    for case in json.loads(path.read_text()):
        if "dWeight" not in case["grads"] or case["op"] != "conv2d":
            continue
        if case["layout"] != "NHWC" or "groups" not in case:
            continue
        if "pad" in case:
            pad = (case["pad"], case["pad"])
        elif case["pads_before"] == case["pads_after"]:
            pad = tuple(case["pads_before"])
        else:
            continue
        for dtype in ("fp16", "bf16"):
            rows.append(
                _shape(
                    case["N"],
                    case["Cin"],
                    case["Cout"],
                    case["H"],
                    case["W"],
                    case["Kh"],
                    case["Kw"],
                    case["stride"],
                    pad[0],
                    d=case["dilation"],
                    g=case["groups"],
                    dtype=dtype,
                    pw=pad[1],
                )
            )
    return rows


def synthetic_problems(specs, arch: str = _cfg.DEFAULT_ARCH) -> list:
    """A seeded problem set reaching every family and launch mode of the catalog,
    including two-stage, grouped-gather and asymmetric-filter direct_wgrad_tiled, and
    small-K depthwise shapes no two-stage instance can split."""
    rng = random.Random(_SEEDS[arch])
    rows = [
        _shape(2, 64, 64, 14, 14, 3, 3, 1, 1),
        _shape(2, 32, 48, 15, 15, 3, 3, 2, 1),
        _shape(4, 64, 128, 28, 28, 1, 1, 2, 0),
        _shape(2, 128, 256, 32, 32, 2, 2, 2, 0),
        _shape(2, 3, 64, 64, 64, 4, 4, 4, 0),
        _shape(2, 3, 128, 224, 224, 16, 16, 16, 0),
        _shape(1, 24, 40, 20, 20, 3, 3, 1, 2, 2),
        _shape(16, 256, 256, 768, 768, 3, 3, 1, 1, dtype="bf16"),
        _shape(1, 8, 320, 32, 32, 3, 3, 1, 1),
        _shape(2, 8, 1280, 16, 16, 3, 3, 1, 1, g=4),
    ]
    # Depthwise group-merge candidates (implicit-GEMM group_merge > 1 needs
    # cpg == kpg == 1), covering the two-stage path explicitly.
    for groups in (4, 8, 16, 64, 128):
        for dtype in ("fp16", "bf16"):
            rows.append(
                _shape(16, groups, groups, 56, 56, 3, 3, 1, 1, g=groups, dtype=dtype)
            )
            rows.append(
                _shape(8, groups, groups, 28, 28, 3, 3, 2, 1, g=groups, dtype=dtype)
            )
    # Grouped-gather shapes: cpg == kpg in {4, 8, 16}.
    for cpg in (4, 8, 16):
        for groups in (2, 4, 8):
            rows.append(
                _shape(8, cpg * groups, cpg * groups, 56, 56, 3, 3, 1, 1, g=groups)
            )
            rows.append(
                _shape(
                    8,
                    cpg * groups,
                    cpg * groups,
                    56,
                    56,
                    3,
                    3,
                    2,
                    1,
                    g=groups,
                    dtype="bf16",
                )
            )
    # Asymmetric-filter direct_wgrad_tiled shapes (rectangular filter + per-axis pad).
    rows.append(_shape(8, 64, 64, 56, 56, 1, 3, 1, 0, pw=1))
    rows.append(_shape(8, 64, 64, 56, 56, 3, 1, 1, 1, pw=0))
    rows.append(_shape(4, 32, 32, 40, 48, 1, 3, 1, 0, pw=1, dtype="bf16"))
    # Small-K depthwise shapes (N*Ho*Wo of 1 or 4): a two-stage instance
    # cannot split them, the path where the engine and the dispatcher must
    # both refuse rather than plan.
    for groups in (4, 64):
        rows.append(_shape(1, groups, groups, 1, 1, 1, 1, g=groups))
        rows.append(_shape(1, groups, groups, 2, 2, 1, 1, g=groups))
    directs = [s for s in specs if s.is_direct and not s.is_helper]
    for spec in directs:
        for _ in range(2):
            cpg = spec.cpg or rng.choice((4, 8, 16, 32, 64))
            kpg = spec.kpg or cpg
            groups = rng.choice((1, 2, 4, 8, 16, 32, 64, 128))
            hw = rng.choice((8, 14, 16, 28, 32, 56, 64))
            rows.append(
                _shape(
                    rng.choice((1, 2, 4, 8, 16)),
                    cpg * groups,
                    kpg * groups,
                    hw,
                    rng.choice((hw, hw + 3)),
                    spec.filter_h,
                    spec.filter_w,
                    spec.stride_h,
                    spec.pad_h,
                    g=groups,
                    pw=spec.pad_w,
                    dtype=spec.dtype,
                )
            )
    for _ in range(80):
        y = rng.choice((1, 1, 3, 3, 5, 7))
        s = rng.choice((1, 1, 1, 2, 2)) if y > 1 else rng.choice((1, 2))
        p = rng.choice((0, (y - 1) // 2, y // 2))
        groups = rng.choice((1, 1, 1, 2, 4, 8))
        cpg = rng.choice((1, 4, 8, 16, 32, 64, 96, 128))
        kpg = rng.choice((8, 16, 32, 64, 128))
        hw = rng.choice((7, 8, 14, 16, 28, 32, 56))
        rows.append(
            _shape(
                rng.choice((1, 2, 4, 8, 16)),
                cpg * groups,
                kpg * groups,
                hw,
                rng.choice((hw, hw + 1)),
                y,
                y,
                s,
                p,
                g=groups,
                dtype=rng.choice(("fp16", "bf16")),
            )
        )
    # An implicit-GEMM GEMM-N past the grid's 65535 x tiles (wg_N = Y*X*C): both
    # engines must refuse it (the launch grid's x cap), not plan it.
    rows.append(_shape(1, 8388608, 4, 1, 1, 3, 3, 1, 1))
    # The model-zoo wgrad shapes rocKE's packaging test checks reachability on,
    # so the C++ plan digests cover the live problems too, not only seeded ones.
    rows += model_zoo_problems()
    seen, out = set(), []
    for row in rows:
        if row not in seen:
            seen.add(row)
            out.append(row)
    for row in _unserved_direct_problems(directs, out):
        if row not in seen:
            seen.add(row)
            out.append(row)
    return out


def _candidate_problems(spec):
    """Shapes on ``spec``'s own filter/stride/padding, small to large: its baked
    channel counts (else a few), then group counts, batch and spatial sizes.
    Three groups come last: a depthwise kernel that bakes channels == 3 (the
    3-channel stem) serves nothing else."""
    cpgs = (spec.cpg,) if spec.cpg else (8, 16, 32)
    kpgs = (spec.kpg,) if spec.kpg else (8, 16, 32, 64)
    for groups in (1, 2, 4, 8, 16, 32, 64, 128, 256, 3):
        for n, hw in ((4, 4), (2, 8), (2, 14), (4, 16), (8, 28), (8, 56), (32, 56)):
            for cpg in cpgs:
                for kpg in kpgs:
                    yield _shape(
                        n,
                        cpg * groups,
                        kpg * groups,
                        hw,
                        hw,
                        spec.filter_h,
                        spec.filter_w,
                        spec.stride_h,
                        spec.pad_h,
                        g=groups,
                        pw=spec.pad_w,
                        dtype=spec.dtype,
                    )


def _unserved_direct_problems(directs, rows) -> list:
    """For each direct instance no problem of ``rows`` serves, the first of a
    fixed list of shapes on its own filter/stride/padding that it does serve,
    so every shipped direct instance has a golden plan."""
    from builders.common.convolution_backward_filter import conv_wgrad_aot_plan

    def caps(spec):
        return (spec.filter_h, spec.filter_w, spec.stride_h, spec.pad_h, spec.pad_w)

    def row_caps(row):
        return (row.Y, row.X, row.sH, row.pH, row.pW)

    by_caps = {}
    for row in rows:
        by_caps.setdefault(row_caps(row), []).append(row)
    added = []
    for spec in directs:
        candidates = by_caps.get(caps(spec), []) + added
        if any(
            row.dtype == spec.dtype and conv_wgrad_aot_plan(spec, row)[0]
            for row in candidates
            if row_caps(row) == caps(spec)
        ):
            continue
        row = next(
            (
                row
                for row in _candidate_problems(spec)
                if conv_wgrad_aot_plan(spec, row)[0]
            ),
            None,
        )
        if row is not None:
            added.append(row)
    return added


def _cpp_int(value: int) -> str:
    return f"{value}LL" if not -(1 << 31) <= value < (1 << 31) else str(value)


def _defaults(arch: str = _cfg.DEFAULT_ARCH) -> dict:
    return {
        field["name"]: field["default_value"]
        for field in _cfg.kmd_fields(arch)
        if "default_value" in field
    }


def _string_fields(arch: str = _cfg.DEFAULT_ARCH) -> tuple:
    return tuple(
        field["name"] for field in _cfg.kmd_fields(arch) if field["type"] == "string"
    )


def _instance_fields(spec) -> str:
    defaults = _defaults(spec.ARCH)
    parts = []
    for field in _cfg.kmd_fields(spec.ARCH):
        name = field["name"]
        if name == _cfg.ATOMIC_16BIT_FIELD:
            value = _cfg.atomic_16bit_split_k(spec)
        else:
            value = getattr(spec, name)
        if name in defaults and value == defaults[name]:
            continue
        parts.append(f"{name}={value}")
    return ";".join(parts)


def _problem_values(problem) -> list:
    return [
        problem.N,
        problem.Hi,
        problem.Wi,
        problem.C,
        problem.K,
        problem.Y,
        problem.X,
        problem.sH,
        problem.sW,
        problem.pH,
        problem.pW,
        problem.dH,
        problem.dW,
        problem.groups,
    ]


def _fold(digests) -> int:
    """A row's digest: FNV-1a 64 over its plans' digests, the adapter's own
    ``fnv1a64`` (bit for bit the C++ ``planDigest``)."""
    from builders.common._conv_aot_common import fnv1a64

    return fnv1a64(digests)


def _step_signatures() -> list:
    """``(abi code, "name:p;name:i;...")`` per plan ABI: the adapter's
    ``gfx950_conv_wgrad_aot_step_signature`` names, each a device pointer
    (``p``) or a by-value i32 (``i``), for the C++ ``stepArguments``."""
    from builders.common.convolution_backward_filter import (
        PLAN_ABI_CODES,
        conv_wgrad_aot_step_signature,
    )

    rows = []
    for abi, code in sorted(PLAN_ABI_CODES.items(), key=lambda item: item[1]):
        arguments = []
        for argument in conv_wgrad_aot_step_signature(abi, "fp16"):
            kind = argument["type"]
            if kind.startswith("ptr<"):
                arguments.append(f"{argument['name']}:p")
            elif kind == "i32":
                arguments.append(f"{argument['name']}:i")
            else:
                raise ValueError(f"{abi}: unexpected kernarg type {kind!r}")
        rows.append((code, ";".join(arguments)))
    return rows


def render(specs, problems, arch: str = _cfg.DEFAULT_ARCH) -> str:
    from builders.common.convolution_backward_filter import conv_wgrad_aot_plan

    namespace = _NAMESPACE_TEMPLATE.format(arch=arch)
    string_fields = _string_fields(arch)
    by_dtype = {
        dtype: [s for s in specs if s.dtype == dtype] for dtype in ("fp16", "bf16")
    }
    rows = []
    full = {}
    for index, problem in enumerate(problems):
        served = []
        digests = []
        for spec in by_dtype[problem.dtype]:
            if spec.is_helper:
                served.append("0")
                continue
            plan, _ = conv_wgrad_aot_plan(spec, problem)
            served.append("1" if plan is not None else "0")
            if plan is None:
                continue
            digests.append(plan.digest())
            kind = (
                spec.direct_variant,
                bool(spec.two_stage),
                len(plan.steps) > 1,
                plan.zero_dw,
                plan.zero_ws,
            )
            if kind not in full:
                full[kind] = (
                    index,
                    by_dtype[problem.dtype].index(spec),
                    plan.serialize(),
                )
        rows.append((index, "".join(served), digests))

    out = [
        "// Copyright © Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier:  MIT",
        "",
        "#pragma once",
        "",
        "// clang-format off",
        "// GENERATED test data, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/",
        "// make_conv_wgrad_aot_test_vectors.py. The shipped catalog's KMD metadata, and the",
        "// launch plans of the rocKE adapter rocke/library/builders/common/",
        "// convolution_backward_filter.py ("
        + ("gfx950_conv_wgrad_aot_plan" if arch == "gfx950" else "conv_wgrad_aot_plan")
        + f") on synthetic problems{'' if arch == 'gfx950' else f' ({arch})'}.",
        "",
        "#include <array>",
        "#include <cstdint>",
        "#include <vector>",
        "",
        f"namespace hip_kernel_provider::kernel_ingestor_engine::{namespace}",
        "{",
        "",
        "/// N, Hi, Wi, C, K, Y, X, sH, sW, pH, pW, dH, dW, groups.",
        "using ProblemValues = std::array<int64_t, 14>;",
        "",
        "struct CatalogInstance",
        "{",
        "    const char* dtype;",
        "    const char* fields;",
        "};",
        "",
        "inline constexpr std::array<const char*, "
        + str(len(string_fields))
        + "> STRING_FIELDS{"
        + ", ".join(f'"{f}"' for f in string_fields)
        + "};",
        "",
        'inline constexpr const char* DEFAULT_FIELDS = "'
        + ";".join(f"{k}={v}" for k, v in _defaults(arch).items())
        + '";',
        "",
        "inline const std::vector<CatalogInstance>& catalogInstances()",
        "{",
        "    static const std::vector<CatalogInstance> s_instances{",
    ]
    for spec in specs:
        out.append(f'        {{"{spec.dtype}", "{_instance_fields(spec)}"}},')
    out += [
        "    };",
        "    return s_instances;",
        "}",
        "",
        "struct ServedRow",
        "{",
        "    ProblemValues problem;",
        "    const char* dtype;",
        "    const char* served;",
        "    uint64_t digest;",
        "};",
        "",
        "inline const std::vector<ServedRow>& servedMatrix()",
        "{",
        "    static const std::vector<ServedRow> s_rows{",
    ]
    for index, served, digests in rows:
        problem = problems[index]
        values = ", ".join(str(v) for v in _problem_values(problem))
        out.append(
            f'        {{{{{values}}}, "{problem.dtype}", "{served}", {_fold(digests)}ULL}},'
        )
    out += [
        "    };",
        "    return s_rows;",
        "}",
        "",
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
        "/// Per plan ABI code (PLAN_ABI_CODES): its kernel arguments as the adapter's",
        "/// gfx950_conv_wgrad_aot_step_signature names them, name:p (device pointer) or",
        "/// name:i (by-value i32), separated by ';'.",
        "struct StepSignature",
        "{",
        "    int64_t abi;",
        "    const char* arguments;",
        "};",
        "",
        "inline const std::vector<StepSignature>& stepSignatures()",
        "{",
        "    static const std::vector<StepSignature> s_signatures{",
    ]
    for code, arguments in _step_signatures():
        out.append(f'        {{{code}, "{arguments}"}},')
    out += [
        "    };",
        "    return s_signatures;",
        "}",
        "",
        f"}} // namespace hip_kernel_provider::kernel_ingestor_engine::{namespace}",
        "",
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_cfg.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--arch", default=_cfg.DEFAULT_ARCH)
    parser.add_argument("--instances", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    _cfg._bind_rocke(args.rocke_root)
    try:
        _cfg._target(args.arch)
    except ValueError as exc:
        parser.error(str(exc))
    identities = []
    for path in args.instances:
        for entry in json.loads(path.read_text()):
            identities.append(entry.get("identity", entry))
    specs = []
    identity_of = {}
    for identity, (spec, reason) in zip(
        identities, _cfg.instance_specs(identities, args.jobs, args.arch)
    ):
        if spec is None:
            print(f"unsupported instance: {reason}", file=sys.stderr)
            return 1
        if spec.instance_id not in identity_of:
            identity_of[spec.instance_id] = identity
            specs.append(spec)
    # The catalog the engine ships, as make_conv_wgrad_aot_config writes it.
    specs, _ = _cfg.shipped_specs(specs, identity_of, args.arch)
    specs.sort(key=lambda s: (s.dtype, s.instance_id))
    problems = synthetic_problems(specs, args.arch)
    args.output.write_text(
        render(specs, problems, args.arch), encoding="utf-8", newline="\n"
    )
    print(f"{len(specs)} instances, {len(problems)} problems written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
