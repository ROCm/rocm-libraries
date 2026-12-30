#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCDHW grouped 3x3x3 descriptors of the gfx950 and gfx942 conv AOT
engines.

The catalogs are ``INSTANCES`` and ``INSTANCES_GFX942`` of rocKE's
``builders/common/convolution_grouped_3d_ncdhw.py``.
``<bundle>_ncdhw_grouped_fp16.kdp.json`` goes into each bundle's root (small, kept in git);
the packs share the matcher of their engine and the dispatch of the bundle's 3-D grouped
pack. The engines read the instance from its label; every other metadata field is a ranking
feature: the KMD default, or the value the bundle's 3-D grouped pack gives it.

    python tools/make_conv3d_grouped_ncdhw_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_grouped_3d_ncdhw.py"
BUILDER = "build_gfx950_conv3d_grouped_ncdhw_aot"
VARIANTS = {
    "fwd": "grouped_halo",
    "dgrad": "grouped_dgrad_mfma",
    "wgrad": "direct_wgrad_grouped_mfma",
}
#: Each engine's field that holds the instances' ordinals, past every one the bundle uses.
ORDINAL_FIELD = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "threads"}
ORDINAL_BASE = 4200
#: The gfx950 ids are the bare instance names; both engines may ship one instance.
KERNEL_ID_PREFIX = {"gfx950": "", "gfx942": "gfx942/"}


def _uuid(name: str) -> str:
    return str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))


def _kernel(
    arch: str, bundle: str, direction: str, kmd: dict, spec, ordinal: int
) -> dict:
    fields = dataclasses.asdict(spec)
    k = spec.kernel_spec()
    values = {
        "pipeline": "direct",
        "epilogue": "direct",
        "direct_variant": VARIANTS[direction],
        "grouped": 1,
        "cpg": k.cg,
        "kpg": k.cg,
        "filter_h": 3,
        "filter_w": 3,
        "stride_h": k.s,
        "stride_w": k.s,
        "pad_h": 1,
        "pad_w": 1,
        "dilation_h": 1,
        "dilation_w": 1,
        "lds_layout": "default",
        "split_k": max(spec.splits, 1),
    }
    metadata = {
        f["name"]: f.get("default_value", 0 if f["type"] == "int" else "none")
        for f in kmd["fields"]
    }
    metadata.update((n, v) for n, v in values.items() if n in metadata)
    metadata.update(fields)
    metadata[ORDINAL_FIELD[direction]] = ORDINAL_BASE + ordinal
    return {
        "version": "1.0",
        "id": _uuid(KERNEL_ID_PREFIX[arch] + spec.instance_id),
        "name": f"{bundle}_{spec.instance_id.replace('-', '_')}",
        "kernel_source": {
            "kind": "rocke",
            "source": SOURCE,
            "builder": BUILDER,
            "spec": fields,
        },
        "metadata": metadata,
        "priority": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--descriptors", required=True, help="the rocKE descriptor directory"
    )
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_grouped_3d_ncdhw as g3

    catalogs = {"gfx950": g3.INSTANCES, "gfx942": g3.INSTANCES_GFX942}
    for (arch, catalog), direction in itertools.product(
        catalogs.items(), ORDINAL_FIELD
    ):
        bundle = Path(a.descriptors) / f"{arch}_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        names = [f["name"] for f in kmd["fields"]]
        spec_fields = [
            f.name for f in dataclasses.fields(g3.Gfx950Conv3dGroupedNcdhwAotSpec)
        ]
        kernels = []
        for label in catalog:
            spec = g3.Gfx950Conv3dGroupedNcdhwAotSpec(label)
            if g3.direction_of(label) != direction:
                continue
            ok, why = g3.supports_gfx950_conv3d_grouped_ncdhw_aot(spec, arch=arch)
            if not ok:
                sys.exit(f"refused: {label}: {why}")
            kernels.append(
                _kernel(arch, bundle.name, direction, kmd, spec, len(kernels) + 1)
            )
        name = f"hipkernel:{bundle.name}_ncdhw_grouped_fp16"
        kdp = {
            "version": "1.0",
            "id": _uuid(name),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_3d_grouped.udd.json")["id"],
            "arch": [arch],
            "provenance": {
                "specialization_contract": {
                    "schema_version": 1,
                    "consumers": [
                        {
                            "engine_id": engine,
                            "kmd_id": kmd["id"],
                            "metadata_fields": spec_fields,
                            "matcher_only_fields": [
                                n for n in names if n not in spec_fields
                            ],
                            "bindings": {n: {"field": n} for n in spec_fields},
                            "vocabulary": {},
                        }
                    ],
                }
            },
            "kernelDescriptors": kernels,
        }
        path = bundle / f"{bundle.name}_ncdhw_grouped_fp16.kdp.json"
        path.write_text(json.dumps(kdp, indent=2) + "\n")
        print(path, len(kernels))


if __name__ == "__main__":
    main()
