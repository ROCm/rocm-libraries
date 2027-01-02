# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The per-arch attention benchmark scripts' command lines, on ``rocke-attention-bench``.

The scripts below are wrappers over this module. Each maps its old flags onto a
spec list and :mod:`benchmarks.common.attention_spec_bench` options, then runs
the harness; nothing here imports torch.

=============================================================  ===================
Script                                                          Entry point
=============================================================  ===================
``benchmarks/{gfx942,gfx950}/attention/decode/benchmark_decode_live.py``      :func:`decode_main`
``benchmarks/{gfx942,gfx950,gfx1250}/attention/prefill/benchmark_prefill2d_live.py``  :func:`prefill2d_main`
``benchmarks/{gfx942,gfx950}/attention/prefill/benchmark_dense_prefill_live.py``  :func:`dense_main`
``benchmarks/gfx1151/attention/benchmark_sdpa.py``                               :func:`sdpa_main`
=============================================================  ===================

Without ``--shapes`` a script runs its arch's committed list in
``benchmarks/specs/``. A flag the harness has no equivalent for is accepted at
its old default and refused (exit 2, naming the reason) at any other value.
``--bench-arg ARG`` (repeatable) passes ``ARG`` to the harness unchanged, for
anything this mapping does not cover (``--check``, ``--gpus``, ``--out``, ...).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.common import attention_spec_convert as C

#: The decode scripts' ``--num-cus-sweep`` defaults.
DECODE_NUM_CUS = {"gfx942": (30, 60, 80, 120), "gfx950": (30, 60, 80, 120, 152, 304)}
#: The prefill2d scripts' ``--num-cus`` defaults.
PREFILL2D_NUM_CUS = {"gfx942": 120, "gfx950": 256, "gfx1250": 256}
#: The legacy scripts' paged-pool cap; the harness sizes the pool to the problem.
CAP_BLOCKS = 65536

_PKG = "attention_baselines"
AITER_UA = f"{_PKG}.aiter_ua:UA"
AITER_UA_2D = f"{_PKG}.aiter_ua:UA_2D"
TORCH_SDPA = f"{_PKG}.torch_sdpa:FLASH"
FLYDSL = f"{_PKG}.flydsl:FLYDSL"
FLYDSL_GFX1250 = f"{_PKG}.flydsl_gfx1250:FLYDSL"

_NO_POOL = "the harness sizes the paged pool to the problem"
_NO_TOL = (
    "the harness checks against the reference's relative bound (--bench-arg=--check)"
)


def _bench_main(argv: Sequence[str]) -> int:
    from benchmarks.common.attention_spec_bench import main

    return main(list(argv))


# ------------------------------------------------------------------ helpers


def _common(ap: argparse.ArgumentParser, *, seed: bool = True) -> None:
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=50, help="timed launches")
    if seed:
        ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--output-json", type=Path, default=None, help="the harness summary JSON"
    )
    ap.add_argument(
        "--bench-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="pass ARG to rocke-attention-bench unchanged (repeatable)",
    )


def _refuse_changed(
    ap: argparse.ArgumentParser,
    args: argparse.Namespace,
    flags: Mapping[str, tuple[Any, str]],
) -> None:
    """``ap.error`` for any ``flags`` entry (``dest: (old default, reason)``)
    whose value is not its old default."""
    for dest, (default, reason) in flags.items():
        if getattr(args, dest) != default:
            flag = "--" + dest.replace("_", "-")
            ap.error(f"{flag} has no rocke-attention-bench equivalent: {reason}")


def _committed(name: str) -> dict[str, Any]:
    return json.loads((C.SPECS_DIR / name).read_text(encoding="utf-8"))


def _spec_dtype(doc: Mapping[str, Any], spec: Mapping[str, Any]) -> Any:
    return spec.get("dtype", doc.get("defaults", {}).get("dtype"))


def _select(
    doc: dict[str, Any],
    *,
    dtype: str | None = None,
    stride: int = 1,
    limit: int | None = None,
) -> dict[str, Any]:
    """``doc`` with its specs filtered to ``dtype``, then every ``stride``-th,
    then the first ``limit``: the scripts' shape selection order."""
    specs = [s for s in doc["specs"] if dtype is None or _spec_dtype(doc, s) == dtype]
    specs = specs[::stride]
    if limit is not None:
        specs = specs[:limit]
    return {**doc, "specs": specs}


def _common_argv(arch: str, args: argparse.Namespace) -> list[str]:
    argv = ["--arch", arch, "--iters", str(args.iterations)]
    argv += ["--warmup", str(args.warmup)]
    if getattr(args, "seed", None) is not None:
        argv += ["--seed", str(args.seed)]
    if args.output_json is not None:
        argv += ["--summary", str(args.output_json)]
    return argv


def _run(
    runs: Sequence[tuple[dict[str, Any], Sequence[str]]],
    extra: Sequence[str],
    run_bench: Callable[[Sequence[str]], int],
) -> int:
    """Run the harness once per ``(spec list, options)``; the first nonzero
    exit status, else 0."""
    status = 0
    with tempfile.TemporaryDirectory(prefix="rocke-legacy-") as tmp:
        for i, (doc, options) in enumerate(runs):
            path = Path(tmp) / f"specs{i}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            rc = run_bench([str(path), *options, *extra])
            status = status or rc
    return status


# ------------------------------------------------------------------- decode


def decode_main(
    arch: str,
    argv: Sequence[str] | None = None,
    *,
    run_bench: Callable[[Sequence[str]], int] = _bench_main,
) -> int:
    """``benchmarks/<arch>/attention/decode/benchmark_decode_live.py``."""
    ap = argparse.ArgumentParser(
        prog=f"benchmark_decode_live ({arch})",
        description=f"{arch} paged decode attention: rocKE vs AITER unified "
        "attention and torch SDPA, on rocke-attention-bench.",
    )
    ap.add_argument(
        "--shapes",
        nargs="+",
        type=Path,
        help=f"decode shapes JSON files (default: specs/decode_{arch}.json)",
    )
    ap.add_argument(
        "--num-cus-sweep",
        nargs="+",
        type=int,
        default=list(DECODE_NUM_CUS[arch]),
        metavar="N",
    )
    ap.add_argument("--cap-blocks", type=int, default=CAP_BLOCKS)
    ap.add_argument("--dtype", choices=("fp16", "bf16"), default=None)
    ap.add_argument("--batch", type=int, default=None, metavar="N")
    ap.add_argument("--limit", type=int, default=None, help="first N shapes")
    ap.add_argument("--softcap", type=float, default=0.0)
    ap.add_argument("--alibi", action="store_true")
    ap.add_argument("--qq-bias", action="store_true")
    ap.add_argument("--flydsl", action="store_true", help="add the FlyDSL baseline")
    _common(ap, seed=False)
    args = ap.parse_args(argv)
    _refuse_changed(
        ap,
        args,
        {
            "cap_blocks": (CAP_BLOCKS, _NO_POOL),
            "qq_bias": (False, "the attention spec cannot describe a QQ bias"),
            "alibi": (
                False,
                f"no {arch} attention kernel takes ALiBi slopes (dispatch "
                "declines it; the gfx1151 specs carry the ALiBi cases)",
            ),
        },
    )
    if args.shapes:
        doc = C.decode_specs(args.shapes, arch=arch).to_json()
    else:
        doc = _committed(f"decode_{arch}.json")
    doc = _select(doc, limit=args.limit)
    for spec in doc["specs"]:
        if args.dtype is not None:
            spec["dtype"] = args.dtype
        if args.batch is not None:
            spec["batch"] = args.batch
        if args.softcap:
            spec["softcap"] = args.softcap
    options = [
        "--direction",
        "fwd",
        "--num-cus",
        ",".join(str(n) for n in args.num_cus_sweep),
        "--baseline",
        AITER_UA,
        "--baseline",
        TORCH_SDPA,
        *(["--baseline", FLYDSL] if args.flydsl else []),
        *_common_argv(arch, args),
    ]
    return _run([(doc, options)], args.bench_arg, run_bench)


# ---------------------------------------------------------------- prefill2d


def _variant_doc(doc: dict[str, Any], variants: Sequence[str], arch: str) -> dict:
    """One spec per (spec, variant): each variant's ``expert`` pin
    (:func:`.attention_spec_convert.prefill2d_variant_pin`), its name in the
    ``variant`` label and, with several variants, in the id."""
    specs = []
    for spec in doc["specs"]:
        for variant in variants:
            one = json.loads(json.dumps(spec))
            if len(variants) > 1:
                one["id"] = f"{spec['id']}/{variant}"
            one["labels"] = {**spec.get("labels", {}), "variant": variant}
            pin = C.prefill2d_variant_pin(arch, variant, spec)
            if pin is not None:
                one["expert"] = pin
            specs.append(one)
    return {**doc, "specs": specs}


def prefill2d_main(
    arch: str,
    argv: Sequence[str] | None = None,
    *,
    run_bench: Callable[[Sequence[str]], int] = _bench_main,
) -> int:
    """``benchmarks/<arch>/attention/prefill/benchmark_prefill2d_live.py``."""
    gfx1250 = arch == "gfx1250"
    ap = argparse.ArgumentParser(
        prog=f"benchmark_prefill2d_live ({arch})",
        description=f"{arch} unified-attention prefill: rocKE vs its baselines, "
        "on rocke-attention-bench.",
    )
    ap.add_argument(
        "--shapes",
        nargs="+",
        type=Path,
        help=f"UA trace / prefill shape files (default: specs/ua_prefill_{arch}.json)",
    )
    ap.add_argument("--dtype", choices=("bf16", "fp16", "all"), default="bf16")
    if not gfx1250:
        pins = C.prefill2d_variant_pins(arch)
        ap.add_argument(
            "--variants",
            nargs="+",
            default=None,
            help=f"any of {' '.join([*pins, 'sweep'])}: prod is the production "
            "selection, sweep is --mode sweep, the rest pin one registered "
            "configuration (default: prod combo fallback; gfx942 bf16: prod "
            "fallback)",
        )
        ap.add_argument("--sweep-candidate-prefix", default="")
        ap.add_argument(
            "--sweep-level", choices=("production", "full"), default="production"
        )
        ap.add_argument("--sweep-tuning-sample", type=int, default=256)
        ap.add_argument("--sweep-seed", type=int, default=0)
        ap.add_argument("--sweep-tuning-id-prefix", default="")
        ap.add_argument("--sweep-limit", type=int, default=0)
        ap.add_argument("--flydsl", action="store_true", help="add the FlyDSL baseline")
    else:
        ap.add_argument(
            "--skip-triton", action="store_true", help="no AITER Triton baseline"
        )
    if arch == "gfx950":
        ap.add_argument(
            "--compile-backend", choices=("auto", "llvm", "hipcc"), default="auto"
        )
    ap.add_argument("--limit", type=int, default=None, help="first N shapes")
    ap.add_argument("--stride", type=int, default=1, help="every Nth shape")
    ap.add_argument("--cap-blocks", type=int, default=CAP_BLOCKS)
    ap.add_argument("--num-cus", type=int, default=PREFILL2D_NUM_CUS[arch])
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument(
        "--shape-utils-path",
        type=Path,
        default=None,
        help="ignored: the shape files convert without the stage-1 shape utilities",
    )
    _common(ap)
    args = ap.parse_args(argv)
    refused: dict[str, tuple[Any, str]] = {
        "cap_blocks": (CAP_BLOCKS, _NO_POOL),
        "tol": (0.05, _NO_TOL),
    }
    if arch == "gfx950":
        refused["compile_backend"] = (
            "auto",
            "the backend is part of each registered configuration (pin one with "
            "--variants)",
        )
    if not gfx1250:
        refused["sweep_seed"] = (0, "the harness's sweep sampling is deterministic")
    _refuse_changed(ap, args, refused)
    if args.stride < 1:
        ap.error("--stride must be >= 1")

    if args.shapes:
        doc = C.ua_specs(args.shapes, arch=arch).to_json()
    else:
        doc = _committed(f"ua_prefill_{arch}.json")
    dtype = None if args.dtype == "all" else args.dtype
    doc = _select(doc, dtype=dtype, stride=args.stride, limit=args.limit)

    # The old script compared every variant to the reference (--tol 0.05):
    # never time a wrong kernel. ``--bench-arg=--no-check`` opts out.
    common = [
        "--direction",
        "fwd",
        "--check",
        "--num-cus",
        str(args.num_cus),
        *_common_argv(arch, args),
    ]
    if gfx1250:
        baselines = ["--baseline", FLYDSL_GFX1250]
        if not args.skip_triton:
            baselines += ["--baseline", AITER_UA_2D]
        return _run([(doc, [*common, *baselines])], args.bench_arg, run_bench)

    baselines = ["--baseline", AITER_UA_2D, "--baseline", TORCH_SDPA]
    if args.flydsl:
        baselines += ["--baseline", FLYDSL]
    variants = args.variants
    if variants is None:
        bf16_only = arch == "gfx942" and args.dtype == "bf16"
        variants = ["prod", "fallback"] if bf16_only else ["prod", "combo", "fallback"]
    for v in variants:
        if v in C.PREFILL2D_DROPPED_VARIANTS:
            ap.error(
                f"variant {v!r} is not available: {C.PREFILL2D_DROPPED_VARIANTS[v]}"
            )
        if v != "sweep" and v not in pins:
            ap.error(f"unknown variant {v!r}: one of {', '.join([*pins, 'sweep'])}")
    runs = []
    pinned = [v for v in dict.fromkeys(variants) if v != "sweep"]
    if pinned:
        runs.append((_variant_doc(doc, pinned, arch), [*common, *baselines]))
    if "sweep" in variants:
        sweep = [
            "--mode",
            "sweep",
            "--sweep-level",
            args.sweep_level,
            "--tuning-sample",
            str(args.sweep_tuning_sample),
            "--candidate-prefix",
            args.sweep_candidate_prefix,
            "--tuning-id-prefix",
            args.sweep_tuning_id_prefix,
            "--sweep-limit",
            str(args.sweep_limit),
        ]
        sweep_common = list(common)
        if args.output_json is not None and pinned:
            # one summary per harness run
            out = args.output_json
            i = sweep_common.index("--summary")
            sweep_common[i + 1] = str(out.with_name(f"{out.stem}.sweep{out.suffix}"))
        # the sweep times the baselines once, as the pinned run already did
        runs.append((doc, [*sweep_common, *sweep, *([] if pinned else baselines)]))
    return _run(runs, args.bench_arg, run_bench)


# -------------------------------------------------------------------- dense

#: gfx950 dense flags that pin one ``expert`` knob of the dense kernel.
_DENSE_KNOBS = {
    "bn": "block_n",
    "waves_per_eu": "waves_per_eu",
    "lds_k_group_pad": "lds_k_group_pad",
    "num_persistent": "num_persistent",
}


def dense_main(
    arch: str,
    argv: Sequence[str] | None = None,
    *,
    run_bench: Callable[[Sequence[str]], int] = _bench_main,
) -> int:
    """``benchmarks/<arch>/attention/prefill/benchmark_dense_prefill_live.py``.

    ``--emit-shapes PATH`` writes the shapes as JSONL for ``mine_shapes.py
    --rocke-bench`` and exits (``attention_spec_convert emit-shapes``)."""
    gfx950 = arch == "gfx950"
    modes = C.DENSE_MODE_CHOICES[arch]
    ap = argparse.ArgumentParser(
        prog=f"benchmark_dense_prefill_live ({arch})",
        description=f"{arch} dense (non-paged) prefill attention, on "
        "rocke-attention-bench.",
    )
    # gfx942 keeps its deferred packed-varlen mode as a choice that runs nothing
    ap.add_argument(
        "--mode", choices=modes if gfx950 else (*modes, "varlen"), default="all"
    )
    ap.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp8") if gfx950 else ("bf16", "fp16"),
        default="bf16",
        help="fp8: bf16 Q / O with FP8 K / V" if gfx950 else None,
    )
    ap.add_argument("--hq", type=int, default=128, help="query heads")
    ap.add_argument("--hkv", type=int, default=8, help="kv heads")
    ap.add_argument("--d", type=int, default=128, help="head size")
    ap.add_argument(
        "--emit-shapes",
        metavar="PATH",
        help="write every shape as JSONL for mine_shapes.py --rocke-bench and exit",
    )
    if gfx950:
        for flag, knob in _DENSE_KNOBS.items():
            ap.add_argument(
                "--" + flag.replace("_", "-"),
                type=int,
                default=None,
                help=f"pin the {knob} knob (default: dispatch's choice)",
            )
    else:
        ap.add_argument("--dry-run", action="store_true", help="list, do not run")
    ap.add_argument("--output-csv", default=None)
    _common(ap)
    args = ap.parse_args(argv)

    if args.emit_shapes:
        if args.dtype == "fp8":
            ap.error(
                "--emit-shapes does not support --dtype fp8: the trace schema "
                "has no KV-storage dtype"
            )
        records = C.dense_shape_records(
            arch, dtype=args.dtype, hq=args.hq, hkv=args.hkv, d=args.d
        )
        Path(args.emit_shapes).write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )
        print(f"wrote {args.emit_shapes}  ({len(records)} shapes)")
        return 0
    if args.mode == "varlen" and not gfx950:
        print(f"{arch} dense prefill: packed varlen is not supported; nothing ran")
        return 3

    doc = C.dense_prefill_specs(
        arch,
        dtype=args.dtype,
        hq=args.hq,
        hkv=args.hkv,
        d=args.d,
        mode=args.mode,
        pins=C.DENSE_PINS[arch],
    ).to_json()
    # The old script was the kernel's numeric gate: check by default
    # (``--bench-arg=--no-check`` opts out).
    options = ["--direction", "fwd", "--check", *_common_argv(arch, args)]
    if gfx950:
        for flag, knob in _DENSE_KNOBS.items():
            value = getattr(args, flag)
            if value is not None:
                options += ["--knob", f"{knob}={value}"]
    elif args.dry_run:
        options.append("--list-only")
    if args.output_csv:
        options += ["--csv", args.output_csv]
    return _run([(doc, options)], args.bench_arg, run_bench)


# ------------------------------------------------------------------ gfx1151


def sdpa_main(
    argv: Sequence[str] | None = None,
    *,
    run_bench: Callable[[Sequence[str]], int] = _bench_main,
) -> int:
    """``benchmarks/gfx1151/attention/benchmark_sdpa.py``: the RDNA WMMA SDPA
    suite (``specs/gfx1151_sdpa.json``), checked against the reference and
    timed from HIP-graph replays, as the script timed it."""
    ap = argparse.ArgumentParser(
        prog="benchmark_sdpa (gfx1151)",
        description="RDNA WMMA SDPA suite on rocke-attention-bench, with --check.",
    )
    ap.add_argument(
        "--graph-count",
        type=int,
        default=32,
        help="launches captured per HIP graph (one replay per timed batch)",
    )
    ap.add_argument("--repeats", type=int, default=7, help="timed batches")
    ap.add_argument("--arch", default=None, help="target arch (default: the device)")
    ap.add_argument(
        "--bench-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="pass ARG to rocke-attention-bench unchanged (repeatable)",
    )
    args = ap.parse_args(argv)
    if args.graph_count < 1 or args.repeats < 1:
        ap.error("--graph-count and --repeats must be >= 1")
    options = [
        "--check",
        "--timing",
        "graph",
        "--iters",
        str(args.graph_count),
        "--batches",
        str(args.repeats),
        *(["--arch", args.arch] if args.arch else []),
    ]
    return _run([(_committed("gfx1151_sdpa.json"), options)], args.bench_arg, run_bench)
