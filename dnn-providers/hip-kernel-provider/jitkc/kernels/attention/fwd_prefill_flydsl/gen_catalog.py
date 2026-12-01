# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Writes flydsl_sdpa_cdna.catalog.json beside this file: FlyDSL's own instance set of the CDNA
generic prefill kernel, one catalog entry per FlyDSL object, for each CDNA target FlyDSL ships.

The instance lists come from the hip kernel provider's FlyDSL generator
(`flydsl/generators/_instances.py`, `sdpa_cdna_instances(arch)`), the list its prebuilt objects
are compiled from. Each entry keeps the object's name and priority, and its knob vector is the
object's metadata (its dtype, then its knobs), so the jitkc engine offers exactly the
variants the prebuilt FlyDSL engine does.

  python3 gen_catalog.py --flydsl <hip-kernel-provider>/flydsl [--check]

--check compares instead of writing, and exits 1 when the catalog is out of date.

jitkc adds its own variants after FlyDSL's (names `jitkc_*`, `jitkc_extras(arch)`): tile and pipelining
choices the gfx950 optimization loop measured ahead of FlyDSL's instances (kernels/attention/NOTES.md).
`--jitkc-extras-only` rewrites just those entries in the existing catalog, without FlyDSL's directory.
"""

import argparse
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "flydsl_sdpa_cdna.catalog.json"
ARCHS = ("gfx950", "gfx942", "gfx90a")


# Base knob vector of a plain (no mask, bias, sink, dropout) object, as FlyDSL's instances spell it.
_PLAIN = {
    "kv_align": 0,
    "waves_per_eu": 0,
    "has_bias": 0,
    "kv_gpfetch": 1,
    "prefer_feature": "none",
    "prefer_min": 0,
    "prefer_max": 0,
    "qk_mask": 0,
    "dv_split": 1,
    "k_chunk": 0,
    "has_sink": 0,
    "bias_kstrided": 0,
    "has_dropout": 0,
    "v_mask": 0,
}


def jitkc_extras(arch: str) -> list:
    """jitkc variants beyond FlyDSL's set (journal: kernels/attention/NOTES.md, gfx950 Step 0).

    gfx950, f16/bf16: block_m 128 and 256 (4 and 8 waves) for head_dim 64 and 128; on the staged
    paths (head_dim 64, non-causal 128, 256) the register K prefetch (k_pipe), non-causal with and
    without the aligned-keys build (kv_align 64). The causal head_dim 128 objects take the DMA path, where neither
    applies."""
    if arch == "gfx942":
        return jitkc_extras_gfx942()
    if arch != "gfx950":
        return []
    out = []
    for dt in ("bf16", "f16"):
        for hd in (64, 128, 256):
            for causal in (0, 1):
                dma = hd == 128 and causal == 1
                bms = (128,) if hd == 256 else (128, 256)
                for bm in bms:
                    # kv_align only drops the non-causal key-padding mask (the causal path masks by branch)
                    pipes = (
                        ((0, 0),)
                        if dma
                        else ((1, 0), (1, 64)) if causal == 0 else ((1, 0),)
                    )
                    for k_pipe, kva in pipes:
                        k = dict(
                            _PLAIN,
                            dtype=dt,
                            head_dim=hd,
                            head_dim_v=hd,
                            causal=causal,
                            block_m=bm,
                            kv_align=kva,
                        )
                        if hd == 256:
                            k["waves_per_eu"] = 1
                        if k_pipe:
                            k["k_pipe"] = 1
                        name = "jitkc_sdpa_cdna_%s_d%d_causal%d_bm%d%s%s" % (
                            dt,
                            hd,
                            causal,
                            bm,
                            "_kva64" if kva else "",
                            "_kp" if k_pipe else "",
                        )
                        out.append(
                            {
                                "name": name,
                                "priority": 90 + (5 if kva else 0),
                                "knobs": k,
                            }
                        )
    return out


def jitkc_extras_gfx942() -> list:
    """gfx942 (journal: kernels/attention/NOTES.md, gfx942 Step 0 re-sweep): head_dim 256 causal at block_m 256 (8
    waves; FlyDSL's set stops at 128), K in 128-column chunks without the KV global prefetch, as FlyDSL's d256
    objects. 1.14x on full causal prefill once the V store is conflict-free; 0.88x under a window (autotune keeps 128
    there). The 512-thread workgroup caps registers at 256: ~32 VGPRs spill (128-144 B scratch).
    """
    out = []
    for dt in ("bf16", "f16"):
        k = dict(
            _PLAIN,
            dtype=dt,
            head_dim=256,
            head_dim_v=256,
            causal=1,
            block_m=256,
            kv_gpfetch=0,
            k_chunk=128,
        )
        out.append(
            {
                "name": "jitkc_sdpa_cdna_%s_d256_causal1_bm256_gpf0_kc128" % dt,
                "priority": 90,
                "knobs": k,
            }
        )
    return out


def catalog(flydsl_dir: Path) -> dict:
    sys.path.insert(0, str(flydsl_dir))
    from generators._instances import sdpa_cdna_instances  # noqa: PLC0415

    archs = {}
    for arch in ARCHS:
        archs[arch] = [
            {
                "name": instance.name,
                "priority": instance.priority,
                "knobs": {"dtype": instance.dtype, **instance.knobs},
            }
            for instance in sdpa_cdna_instances(arch)
        ] + jitkc_extras(arch)
    return {"archs": archs}


def with_extras(cat: dict) -> dict:
    """The catalog with its jitkc entries replaced by jitkc_extras()."""
    archs = {}
    for arch, rows in cat["archs"].items():
        archs[arch] = [
            r for r in rows if not r["name"].startswith("jitkc_")
        ] + jitkc_extras(arch)
    return {"archs": archs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--flydsl",
        type=Path,
        help="the hip kernel provider's flydsl/ directory",
    )
    parser.add_argument(
        "--jitkc-extras-only",
        action="store_true",
        help="rewrite only the jitkc_* entries of the existing catalog (no FlyDSL directory needed)",
    )
    parser.add_argument(
        "--check", action="store_true", help="compare instead of writing"
    )
    args = parser.parse_args()
    if args.jitkc_extras_only:
        cat = with_extras(json.loads(OUT.read_text()))
    elif args.flydsl is None:
        parser.error("--flydsl is required (or --jitkc-extras-only)")
    else:
        cat = catalog(args.flydsl.resolve())
    text = json.dumps(cat, indent=1) + "\n"
    if args.check:
        if OUT.read_text() != text:
            print(
                f"{OUT.name} differs from FlyDSL's instance lists; rerun without --check"
            )
            return 1
        print(f"{OUT.name} matches FlyDSL's instance lists")
        return 0
    OUT.write_text(text)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
