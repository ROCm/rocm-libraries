# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Command line of the conv block benchmarks.

From ``rocke/library`` with ``platform/python`` and ``.`` on ``PYTHONPATH``::

    python -m benchmarks.common.conv_blocks run [--block NAME] -o DIR
    python -m benchmarks.common.conv_blocks run --base REF -o DIR
    python -m benchmarks.common.conv_blocks diff BASE_DIR HEAD_DIR
    python -m benchmarks.common.conv_blocks export -o DIR      # host only
    python -m benchmarks.common.conv_blocks configs --top 10   # host only
    python -m benchmarks.common.conv_blocks ab --instance ID --base REF -o DIR

``run`` and ``ab`` need a device of ``--arch``. See the package README.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .block_kernels import BLOCKS
from .config import DEFAULT_CONFIGS, BlockConfig, config_from_record


def _configs(args: argparse.Namespace) -> list[BlockConfig]:
    if not args.config:
        return list(DEFAULT_CONFIGS)
    return [config_from_record(json.loads(text)) for text in args.config]


def _blocks(args: argparse.Namespace) -> list[str]:
    return args.block or list(BLOCKS)


def _catalog_records(arch: str) -> list[dict]:
    """Every implicit-GEMM record of ``arch``'s instance lists."""
    lists = Path(__file__).resolve().parents[3] / "dispatch"
    records = []
    for path in sorted(
        (lists / "grouped_convolution_instances").glob(f"{arch}_*.json")
    ):
        for record in json.loads(path.read_text())["instances"]:
            if record.get("algorithm") == "implicit_gemm":
                records.append(record)
    return records


def _cmd_configs(args: argparse.Namespace) -> int:
    """Print the commonest block configs of the arch's instance lists."""
    records = _catalog_records(args.arch)
    tally: collections.Counter = collections.Counter()
    for record in records:
        try:
            config = config_from_record(record)
        except ValueError:
            continue
        tally[json.dumps(config.to_json(), sort_keys=True)] += 1
    print(
        f"{len(records)} implicit_gemm records on {args.arch}, "
        f"{len(tally)} distinct block configs; instances per config:"
    )
    for text, count in tally.most_common(args.top):
        print(f"{count:5d}  --config '{text}'")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from .export import export_arms

    manifest = export_arms(_configs(args), _blocks(args), args.arch, args.output)
    for e in manifest["entries"]:
        detail = e.get("ir_sha256", e.get("reason", ""))[:16]
        kind = e["kind"] + (f"/{e['variant']}" if "variant" in e else "")
        print(f"{e['status']:11s} {kind:20s} {detail:16s} {e['label']}")
    return 0 if all(e["status"] != "error" for e in manifest["entries"]) else 1


def _cmd_run(args: argparse.Namespace) -> int:
    from .run import run

    result = run(
        arch=args.arch,
        configs=_configs(args),
        blocks=_blocks(args),
        out_dir=args.output,
        base_ref=args.base,
        base_tree=args.base_tree,
        rounds=args.rounds,
        target_ms=args.target_ms,
        sample_ms=args.sample_ms,
        seed=args.seed,
    )
    bad = [r for r in result["rows"] if r["status"] not in ("ok", "unsupported")]
    return 1 if bad else 0


def _cmd_diff(args: argparse.Namespace) -> int:
    from .run import run_diff

    return run_diff(args.base_dir, args.head_dir)


def _cmd_ab(args: argparse.Namespace) -> int:
    from .ab import run_ab

    return run_ab(args)


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``python -m benchmarks.common.conv_blocks``."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.common.conv_blocks",
        description="Block microbenchmarks of the conv kernels' shared helpers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arch", default="gfx950")
        p.add_argument(
            "--block", action="append", choices=sorted(BLOCKS), help="repeatable"
        )
        p.add_argument(
            "--config",
            action="append",
            help="an implicit_gemm instance record as JSON (repeatable); "
            "default: the built-in configs, see the configs command",
        )
        p.add_argument("-o", "--output", type=Path, required=True)

    p_run = sub.add_parser("run", help="check and time the blocks on the device")
    common(p_run)
    group = p_run.add_mutually_exclusive_group()
    group.add_argument("--base", help="git revision to build the base blocks from")
    group.add_argument(
        "--base-tree", type=Path, help="a checkout to build the base blocks from"
    )
    p_run.add_argument("--rounds", type=int, default=24)
    p_run.add_argument("--target-ms", type=float, default=2.0)
    p_run.add_argument("--sample-ms", type=float, default=20.0)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.set_defaults(func=_cmd_run)

    p_export = sub.add_parser("export", help="build and compile only (no device)")
    common(p_export)
    p_export.set_defaults(func=_cmd_export)

    p_diff = sub.add_parser("diff", help="compare two run output directories")
    p_diff.add_argument("base_dir", type=Path)
    p_diff.add_argument("head_dir", type=Path)
    p_diff.set_defaults(func=_cmd_diff)

    p_cfg = sub.add_parser("configs", help="tally the arch's instance lists")
    p_cfg.add_argument("--arch", default="gfx950")
    p_cfg.add_argument("--top", type=int, default=10)
    p_cfg.set_defaults(func=_cmd_configs)

    p_ab = sub.add_parser("ab", help="whole-kernel A/B of one catalog instance")
    p_ab.add_argument("--instance", required=True, help="catalog instance id")
    p_ab.add_argument("--base", required=True, help="git revision of the base arm")
    p_ab.add_argument(
        "--head", help="git revision of the head arm (default: this tree)"
    )
    p_ab.add_argument("--shape", help="N,C,H,W,K of the problem (default: derived)")
    p_ab.add_argument("--rounds", type=int, default=24)
    p_ab.add_argument("--sample-ms", type=float, default=20.0)
    p_ab.add_argument("--seed", type=int, default=0)
    p_ab.add_argument("-o", "--output", type=Path, required=True)
    p_ab.set_defaults(func=_cmd_ab)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
