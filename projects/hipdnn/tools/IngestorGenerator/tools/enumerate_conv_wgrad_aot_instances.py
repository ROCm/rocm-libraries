#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build the rocKE backward-weight conv AOT instance lists the hipkernel wgrad pack ships.

gfx950 only. The catalog is rocKE's own registered instance list
(``dispatch/grouped_convolution_instances/gfx950_wgrad.json``, read with
:func:`read_rocke_catalog`) -- rocKE is the only source of "what instances
exist"; this tool mirrors nothing by hand. :data:`EXCLUDES` (optional; empty
when absent) names instances rocKE registers that the pack must not ship, each
with a reason.

Every entry must convert (``make_conv_wgrad_aot_config.py``); nothing is
dropped silently. A folded direct family (``kernels.conv.direct_variants.DIRECT_WGRAD_FOLDED``)
pulls in ``direct_wgrad_fold``, keyed by the taps it folds
(``direct_wgrad_fold_knobs``); a ``two_stage`` implicit-GEMM instance pulls in
``direct_wgrad_reduce``, keyed by its replica count and dtype
(``kernels.conv.direct_aot_jobs.wgrad_reduce_identity``), as does a
``direct_wgrad_tiled`` instance writing fp32 dW (at one replica, a cast) -- this tool asks
rocKE for both rather than restating the rule, so a family that gains or loses
a helper needs no change here.

The output is one JSON list per dtype (:data:`INSTANCE_LIST`), one compact
identity per line, ordered by family (implicit GEMM, direct, helper), then
``stable_hash``::

    python tools/enumerate_conv_wgrad_aot_instances.py \\
        --rocke-root "$ROCKE" --output-dir configs
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402
import make_conv_wgrad_aot_config as _cfg  # noqa: E402

ARCH = _cfg.ARCH
DTYPES = _common.DTYPES

INSTANCE_LIST = "gfx950_conv_wgrad_aot_{dtype}.instances.json"
DEFAULT_OUTPUT_DIR = _common.DEFAULT_OUTPUT_DIR
EXCLUDES = str(DEFAULT_OUTPUT_DIR / "gfx950_conv_wgrad_aot.excludes.json")
FAMILIES = ("implicit", "direct", "helper")

_bind_rocke = _common.bind_rocke
read_rocke_catalog = _common.read_rocke_catalog
DEFAULT_ROCKE_ROOT = _cfg.DEFAULT_ROCKE_ROOT
read_excludes = _common.read_excludes
stable_hash = _common.stable_hash
compact_identity = _common.compact_identity
write_instances = _common.write_instances
identity_label = _common.identity_label


def family(identity: dict) -> str:
    """``implicit``, ``direct`` or ``helper`` (a wgrad fold or reduce)."""
    if identity["algorithm"] == "implicit_gemm":
        return "implicit"
    if identity["direction"] == "direct_wgrad_helper":
        return "helper"
    return "direct"


def check_flavor(identities: list) -> int:
    """0 when this process lowers the LLVM flavor the catalog's identities are
    named for; otherwise an error naming ``ROCKE_LLVM_FLAVOR``."""
    from kernels.conv.kernel_identity import current_llvm_flavor

    wanted = sorted({i["llvm_flavor"] for i in identities})
    have = current_llvm_flavor()
    if wanted and have not in wanted:
        print(
            f"the catalog's instances are named for LLVM flavor {'/'.join(wanted)}, "
            f"this process lowers {have}: rerun with ROCKE_LLVM_FLAVOR={wanted[0]}",
            file=sys.stderr,
        )
        return 1
    return 0


def twin_single_stage_split_k(identities: list) -> tuple:
    """``(listed, twinned)``: every implicit-GEMM identity that splits K in one stage
    (``split_k > 1``, not ``two_stage``) reduces its partial sums through the packed
    16-bit atomic, which rounds each one and is nondeterministic, so it is not shipped
    as is. It is shipped as its two-stage twin (:func:`conv_aot_common.two_stage_twin`,
    fp32 workspace) instead, unless the catalog already lists a two-stage instance of the same tile, pipeline,
    group_merge and split_k.
    ``twinned`` are the single-stage identities that were replaced."""
    from benchmarks.common.kernel_cache import KernelIdentity

    kept, twinned = [], []
    for identity in identities:
        ident = KernelIdentity.from_dict(identity)
        if not ident.is_direct and ident.split_k > 1 and not ident.two_stage:
            twinned.append(identity)
        else:
            kept.append(identity)
    def tile_key(i):
        return tuple(
            i.get(n)
            for n in (
                "dtype_a", "tile_m", "tile_n", "tile_k", "warp_m", "warp_n",
                "warp_tile_m", "warp_tile_n", "warp_tile_k", "pipeline",
                "group_merge", "split_k",
            )
        )

    have = {
        tile_key(i)
        for i in kept
        if i["algorithm"] == "implicit_gemm" and i.get("two_stage")
    }
    for identity in twinned:
        twin = _common.two_stage_twin(identity)
        if tile_key(twin) not in have:
            have.add(tile_key(twin))
            kept.append(twin)
    return kept, twinned


def helper_identities(identity: dict) -> list:
    """The helper identities a wgrad identity's pipeline launches: the fold
    helper of a folded direct family, or the reduce helper of a two-stage
    implicit-GEMM instance or of an fp32-dW ``direct_wgrad_tiled`` one (its
    cast); ``[]`` for anything else."""
    from benchmarks.common.kernel_cache import KernelIdentity
    from kernels.conv.direct_aot_jobs import _caps_of, wgrad_reduce_identity
    from kernels.conv.direct_variants import (
        DIRECT_WGRAD_FOLD,
        DIRECT_WGRAD_FOLDED,
        DIRECT_WGRAD_TILED,
        direct_wgrad_fold_knobs,
    )

    ident = KernelIdentity.from_dict(identity)
    if not ident.is_direct and ident.two_stage:
        from kernels.common.conv_implicit_gemm_wgrad import _DEFAULT_WS_REPLICAS

        helper = wgrad_reduce_identity(
            ident.arch,
            ident.wave_size,
            ident.ws_replicas or _DEFAULT_WS_REPLICAS,
            ident.dtype_d,
            dtype_d=ident.dtype_d,
            llvm_flavor=ident.llvm_flavor,
        )
        return [helper.to_dict()]
    if ident.algorithm == DIRECT_WGRAD_TILED and not json.loads(ident.knobs).get(
        "dw16"
    ):
        # An fp32-dW tiled kernel accumulates into a workspace the reduce
        # helper, at one replica, casts into the native-width dW.
        helper = wgrad_reduce_identity(
            ident.arch,
            ident.wave_size,
            _cfg._adapter().TILED_CAST_WS_REPLICAS,
            ident.dtype_d,
            dtype_d=ident.dtype_d,
            llvm_flavor=ident.llvm_flavor,
        )
        return [helper.to_dict()]
    if ident.algorithm in DIRECT_WGRAD_FOLDED:
        caps = _caps_of(ident)
        # The packaged fold casts its fp32 partial sums down to dW's native
        # dtype (the engine allocates dW at that width), so its identity
        # states ``out`` -- the AOT cache's own fold (fp32 dW, no ``out``) is
        # another binary and must not share its key.
        fold_knobs = {
            **direct_wgrad_fold_knobs(ident.algorithm, caps.KH, caps.KW, caps.cpg),
            "out": ident.dtype_a,
        }
        from benchmarks.common.direct_kernel_sweep import _helper_identity

        helper = _helper_identity(
            ident.arch,
            ident.wave_size,
            DIRECT_WGRAD_FOLD,
            caps,
            fold_knobs,
            ident.dtype_a,
            llvm_flavor=ident.llvm_flavor,
        )
        return [helper.to_dict()]
    return []


def with_helpers(identities: list) -> list:
    """``identities`` plus every helper each one needs, each once, in order."""
    out, seen = [], set()
    for identity in identities:
        for entry in [identity, *helper_identities(identity)]:
            key = stable_hash(entry)
            if key not in seen:
                seen.add(key)
                out.append(entry)
    return out


def validate(identities: list, jobs: int = 1) -> list:
    """``(stable_hash, reason)`` for each identity the converter rejects."""
    converted = _cfg.instance_specs(identities, jobs)
    return [
        (stable_hash(identity), reason)
        for identity, (spec, reason) in zip(identities, converted)
        if spec is None
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rocke-root",
        type=Path,
        default=DEFAULT_ROCKE_ROOT,
        help="rocKE tree (platform/, library/); default: the in-repo tree.",
    )
    parser.add_argument(
        "--excludes",
        type=Path,
        default=None,
        help="Known-bug exclusions from rocKE's catalog, JSON "
        '[{"label":..., "reason":...}, ...] (default: '
        f"{EXCLUDES}; absent file means none).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder for the per-dtype lists ({INSTANCE_LIST}; default: "
        "%(default)s).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    if args.excludes is None:
        args.excludes = Path(EXCLUDES)
    _bind_rocke(args.rocke_root)

    rocke_catalog = read_rocke_catalog("wgrad", ARCH)
    excludes = read_excludes(args.excludes)
    listed = rocke_catalog
    if excludes:
        listed = _common.apply_excludes(
            listed, excludes, args.excludes, f"rocKE's {ARCH} wgrad catalog"
        )
        if listed is None:
            return 1
    rc = check_flavor(listed)
    if rc:
        return rc
    listed, atomic = twin_single_stage_split_k(listed)
    if atomic:
        print(
            f"{len(atomic)} single-stage split-K implicit-GEMM instance(s) of rocKE's "
            f"{ARCH} wgrad catalog are packaged as two-stage twins (16-bit atomic "
            "reduction is not shipped)",
            file=sys.stderr,
        )
    others = sorted({i["dtype_a"] for i in listed} - set(DTYPES))
    if others:
        print(
            f"rocKE's {ARCH} wgrad catalog: dtype(s) {others} are not packaged",
            file=sys.stderr,
        )
        return 1
    helpers_listed = [i for i in listed if family(i) == "helper"]
    if helpers_listed:
        print(
            f"rocKE's {ARCH} wgrad catalog: helper kernels are derived, not "
            f"registered: {identity_label(helpers_listed[0])}",
            file=sys.stderr,
        )
        return 1

    lists, failed = {}, False
    print(f"{'dtype':6s} {'implicit':>8s} {'direct':>6s} {'helper':>6s}")
    for dtype in sorted(DTYPES):
        identities = with_helpers([i for i in listed if i["dtype_a"] == dtype])
        for instance_id, reason in validate(identities, args.jobs):
            print(f"unsupported instance {instance_id}: {reason}", file=sys.stderr)
            failed = True
        families = collections.defaultdict(list)
        for identity in identities:
            families[family(identity)].append((stable_hash(identity), identity))
        print(
            f"{dtype:6s} "
            + " ".join(f"{len(families[f]):{w}d}" for f, w in zip(FAMILIES, (8, 6, 6)))
        )
        lists[dtype] = [i for f in FAMILIES for _, i in sorted(families[f])]
    if failed:
        print("unsupported catalog entries; nothing written", file=sys.stderr)
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dtype, identities in lists.items():
        path = args.output_dir / INSTANCE_LIST.format(dtype=dtype)
        write_instances(path, identities)
        print(f"{len(identities)} instance(s) written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
