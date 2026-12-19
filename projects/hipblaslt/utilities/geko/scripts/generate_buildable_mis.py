#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regenerate GEKO's MI lists using CPU-only TensileLite source generation."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geko.config_generator.mi_candidates import MI_LISTS_DIR, utc_today
from geko.config_generator.mi_grid import classify_candidates, write_mi_list
from geko.config_generator.mi_probe import SubtileOnly
from geko.paths import resolve_hipblaslt_path


def _gemm_type(value):
    fields = value.split(":")
    if len(fields) != 3 or not all(fields):
        raise argparse.ArgumentTypeError("expected A:D:C, e.g. B:B:S")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, help="GEKO ARCH, e.g. gfx950")
    parser.add_argument("--types", nargs="+", required=True, type=_gemm_type, metavar="A:D:C")
    layouts = ("TN", "NN", "NT", "TT")
    parser.add_argument("--layouts", nargs="+", choices=layouts, default=layouts)
    parser.add_argument("--workers", type=int, default=4, help="CPU workers (default: 4)")
    parser.add_argument("--hipblaslt", type=Path, help="hipBLASLt checkout (or set GEKO_HIPBLASLT_PATH)")
    parser.add_argument("--output-dir", type=Path, help="list root (default: mi_lists/ or mi_exclusions/ in GEKO)")
    parser.add_argument("--format", choices=("include", "exclude"), default="include",
                        help="include (default) is read by MI Designer; exclude is a separate export")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    hipblaslt = resolve_hipblaslt_path(args.hipblaslt, anchor=__file__)
    output = args.output_dir or (MI_LISTS_DIR if args.format == "include" else MI_LISTS_DIR.with_name("mi_exclusions"))
    revision = subprocess.run(["git", "-C", str(hipblaslt), "rev-parse", "--short=10", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    source = f"rocm-libraries {revision}, {utc_today().isoformat()}"
    written = 0
    for dtype in args.types:
        for layout in args.layouts:
            print(f"{args.arch} {dtype} {layout}: probing candidates", flush=True)
            try:
                result = classify_candidates(args.arch, dtype, layout, hipblaslt, args.workers)
            except SubtileOnly as error:
                print(f"  skipped: {error}", flush=True)
                continue
            path = output / result.arch / f"{result.gemm_name}.yaml"
            write_mi_list(path, result, source, list_format=args.format)
            kept = sum(verdict != "excluded" for verdict in result.verdicts.values())
            print(f"  -> {path} ({kept}/{len(result.verdicts)} kept)", flush=True)
            written += 1
    if not written:
        parser.exit(1, f"No list written: every requested GEMM on {args.arch} was skipped.\n")


if __name__ == "__main__":
    main()
