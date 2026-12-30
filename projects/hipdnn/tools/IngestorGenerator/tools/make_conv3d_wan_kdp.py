#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the NDHWC 3x3x3 KDPs of the gfx942 conv AOT engines.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_wan_3d.py``. A bundle
gets ``<bundle>_3d_wan.kdp.json`` (one launch), and the backward-weight one also
``<bundle>_3d_wan_fold.kdp.json`` (the gradient kernel and its slab folds); both sit in the
bundle's root (small, kept in git). Every metadata field the engine's matcher does not read
is a ranking feature: the KMD default, or the spec's knob of that name.

    python tools/make_conv3d_wan_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_wan_3d.py"
BUILDER = "build_gfx942_conv3d_wan_aot"
#: The knob holding an instance's ordinal, which keeps each enrolled knob tuple of the
#: engine apart, and where the ordinals start: past every one another pack uses.
ORDINALS = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "threads"}
ORDINAL_BASE = 9000


def write_bundle(bundle: Path, direction: str, wan) -> None:
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    names = [f["name"] for f in kmd["fields"]]
    spec_fields = [f.name for f in dataclasses.fields(wan.Gfx942Conv3dWanAotSpec)]
    packs: dict[str, list] = {"": [], "_fold": []}
    for ordinal, label in enumerate(wan.LABELS[direction], 1):
        spec = wan.Gfx942Conv3dWanAotSpec(label)
        ok, why = wan.supports_gfx942_conv3d_wan_aot(spec)
        if not ok:
            sys.exit(f"refused: {label}: {why}")
        fields = dataclasses.asdict(spec)
        knobs = spec.kernel_spec()
        metadata = {}
        for field in kmd["fields"]:
            value = getattr(knobs, field["name"], None)
            if isinstance(value, bool):
                value = int(value)
            if not isinstance(value, str if field["type"] == "string" else int):
                neutral = "" if field["type"] == "string" else 0
                value = field.get("default_value", neutral)
            metadata[field["name"]] = value
        metadata.update(fields)
        metadata[ORDINALS[direction]] = ORDINAL_BASE + ordinal
        launch = lambda builder: {  # noqa: E731
            "kind": "rocke",
            "source": SOURCE,
            "builder": builder,
            "spec": fields,
        }
        ident = uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"3d:{label}")
        kernel = {
            "version": "1.0",
            "id": str(ident),
            "name": f"{bundle.name}_3d_wan_{ident.hex[:20]}",
        }
        if spec.is_two_stage:
            kernel["version"] = "1.1"
            kernel["sources"] = {
                "conv": launch(BUILDER),
                **{f"fold{n}": launch(f"{BUILDER}_fold{n}") for n in wan.FOLD_SLABS},
            }
        else:
            kernel["kernel_source"] = launch(BUILDER)
        packs["_fold" if spec.is_two_stage else ""].append(
            {**kernel, "metadata": metadata, "priority": 0}
        )
    for suffix, kernels in packs.items():
        if not kernels:
            continue
        name = f"hipkernel:{bundle.name}_3d_wan{suffix}"
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_3d_wan{suffix}.udd.json")["id"],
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
            "arch": ["gfx942"],
            "kernelDescriptors": kernels,
        }
        path = bundle / f"{bundle.name}_3d_wan{suffix}.kdp.json"
        path.write_text(json.dumps(kdp, indent=2) + "\n")
        print(path, len(kernels))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--descriptors", required=True, help="the directory of the engine bundles"
    )
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_wan_3d as wan

    for direction in ORDINALS:
        bundle = Path(a.descriptors) / f"gfx942_conv_{direction}_aot"
        write_bundle(bundle, direction, wan)


if __name__ == "__main__":
    main()
