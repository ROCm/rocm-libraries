#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the 3-D grouped KDPs of the gfx950 fwd, dgrad and wgrad conv AOT engines.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_grouped_3d.py``. Each
bundle gets one small descriptor file in its root, kept in git:
``<bundle>_3d_grouped.kdp.json``. The engines read the instance from its label; every other
metadata field is a ranking feature: the KMD default, or the label's part of that name.

    python tools/make_conv3d_grouped_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_grouped_3d.py"
BUILDER = "build_gfx950_conv3d_grouped_aot"
VARIANTS = {
    "fwd": "grouped_halo",
    "dgrad": "grouped_dgrad_mfma",
    "wgrad": "direct_wgrad_grouped_mfma",
}
#: The instances' ordinals start past every one the 2-D packs of the field use, which
#: keeps each enrolled knob tuple of an engine apart.
ORDINAL_FIELD = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "threads"}
ORDINAL_BASE = 4000


def _metadata(kmd: dict, spec, ordinal: int) -> dict:
    q = spec.parts()
    out = {
        f["name"]: f.get("default_value", 0 if f["type"] == "int" else "none")
        for f in kmd["fields"]
    }
    values = dict(
        pipeline="direct",
        epilogue="direct",
        direct_variant=VARIANTS[q["direction"]],
        grouped=1,
        filter_h=3,
        filter_w=3,
        stride_h=q["s"],
        stride_w=q["s"],
        pad_h=1,
        pad_w=1,
        dilation_h=1,
        dilation_w=1,
        cpg=q["cg"],
        kpg=q["cg"],
        block_groups=q["bg"],
        block_h=q["th"],
        split_k=max(q["sp"], 1),
        lds_layout="default",
    )
    out.update((k, v) for k, v in values.items() if k in out)
    out[ORDINAL_FIELD[q["direction"]]] = ORDINAL_BASE + ordinal
    out.update(dataclasses.asdict(spec))
    return out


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
    import builders.common.convolution_grouped_3d as g3

    namespace = _common.INSTANCE_UUID_NAMESPACE
    for direction in g3.DIRECTIONS:
        bundle = Path(a.descriptors) / f"gfx950_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        names = [f["name"] for f in kmd["fields"]]
        spec_fields = [
            f.name for f in dataclasses.fields(g3.Gfx950Conv3dGroupedAotSpec)
        ]
        kernels = []
        for ordinal, label in enumerate(g3.LABELS, 1):
            spec = g3.Gfx950Conv3dGroupedAotSpec(label)
            if spec.parts()["direction"] != direction:
                continue
            ok, why = g3.supports_gfx950_conv3d_grouped_aot(spec)
            if not ok:
                sys.exit(f"refused: {label}: {why}")
            ident = uuid.uuid5(namespace, label)
            kernels.append(
                {
                    "version": "1.0",
                    "id": str(ident),
                    "name": f"{bundle.name}_3d_grouped_{ident.hex[:20]}",
                    "kernel_source": {
                        "kind": "rocke",
                        "source": SOURCE,
                        "builder": BUILDER,
                        "spec": dataclasses.asdict(spec),
                    },
                    "metadata": _metadata(kmd, spec, ordinal),
                    "priority": 0,
                }
            )
        name = f"hipkernel:{bundle.name}_3d_grouped"
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(namespace, name)),
            "name": name,
            # The engine's own matcher: a new one would unbind its trained rankers.
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_3d_grouped.udd.json")["id"],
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
                            "bindings": {f: {"field": f} for f in spec_fields},
                            "vocabulary": {},
                        }
                    ],
                }
            },
            "arch": ["gfx950"],
            "kernelDescriptors": kernels,
        }
        path = bundle / f"{bundle.name}_3d_grouped.kdp.json"
        path.write_text(json.dumps(kdp, indent=2) + "\n")
        print(path, len(kernels))


if __name__ == "__main__":
    main()
