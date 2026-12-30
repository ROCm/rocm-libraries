#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the NDHWC 3x3x3 KDPs of the gfx942 conv AOT engines.

The catalogs are ``LABELS`` of rocKE's ``builders/common/convolution_wan_3d.py`` and
``convolution_wan_3d_dense.py``. A bundle gets ``<bundle>_3d_wan.kdp.json`` and
``<bundle>_3d_wan_dense.kdp.json`` (one launch), and ``.._fold.kdp.json`` next to them (a
kernel and its folds); all sit in the bundle's root (small, kept in git). Every metadata field the engine's matcher does not read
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

#: The knob holding an instance's ordinal, which keeps each enrolled knob tuple of the
#: engine apart, and where the ordinals start: past every one another pack uses.
ORDINALS = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "threads"}
ORDINAL_BASE = 9000


@dataclasses.dataclass(frozen=True)
class Catalog:
    """One rocKE catalog: its module, the spec and builder names, its files' stem, its first
    ordinal, the slab counts of an instance's folds (0: the one fold without a count) and the
    dispatches of its packs."""

    module: object
    spec: str
    builder: str
    stem: str
    ordinal_base: int
    folds: object
    dispatch: str
    fold_dispatch: str

    @property
    def source(self) -> str:
        return f"builders/common/{self.module.__name__.rpartition('.')[2]}.py"


def write_bundle(bundle: Path, direction: str, catalog: Catalog) -> None:
    wan = catalog.module
    spec_type = getattr(wan, catalog.spec)
    supports = getattr(wan, catalog.builder.replace("build_", "supports_", 1))
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    names = [f["name"] for f in kmd["fields"]]
    spec_fields = [f.name for f in dataclasses.fields(spec_type)]
    packs: dict[str, list] = {"": [], "_fold": []}
    for ordinal, label in enumerate(wan.LABELS[direction], 1):
        spec = spec_type(label)
        ok, why = supports(spec)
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
        metadata[ORDINALS[direction]] = catalog.ordinal_base + ordinal
        launch = lambda builder: {  # noqa: E731
            "kind": "rocke",
            "source": catalog.source,
            "builder": builder,
            "spec": fields,
        }
        ident = uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"3d:{label}")
        kernel = {
            "version": "1.0",
            "id": str(ident),
            "name": f"{bundle.name}_{catalog.stem}_{ident.hex[:20]}",
        }
        folds = catalog.folds(spec)
        if folds:
            kernel["version"] = "1.1"
            kernel["sources"] = {
                "conv": launch(catalog.builder),
                **{
                    f"fold{n or ''}": launch(f"{catalog.builder}_fold{n or ''}")
                    for n in folds
                },
            }
        else:
            kernel["kernel_source"] = launch(catalog.builder)
        packs["_fold" if folds else ""].append(
            {**kernel, "metadata": metadata, "priority": 0}
        )
    for suffix, kernels in packs.items():
        if not kernels:
            continue
        name = f"hipkernel:{bundle.name}_{catalog.stem}{suffix}"
        dispatch = catalog.fold_dispatch if suffix else catalog.dispatch
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_{dispatch}.udd.json")["id"],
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
        path = bundle / f"{bundle.name}_{catalog.stem}{suffix}.kdp.json"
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
    import builders.common.convolution_wan_3d_dense as dense

    catalogs = (
        Catalog(
            wan,
            "Gfx942Conv3dWanAotSpec",
            "build_gfx942_conv3d_wan_aot",
            "3d_wan",
            ORDINAL_BASE,
            lambda spec: wan.FOLD_SLABS if spec.is_two_stage else (),
            "3d_wan",
            "3d_wan_fold",
        ),
        Catalog(
            dense,
            "Gfx942Conv3dWanDenseAotSpec",
            "build_gfx942_conv3d_wan_dense_aot",
            "3d_wan_dense",
            ORDINAL_BASE + 100,
            lambda spec: spec.fold_slabs,
            "3d_wan",
            "3d_wan_dense_fold",
        ),
    )
    for direction in ORDINALS:
        bundle = Path(a.descriptors) / f"gfx942_conv_{direction}_aot"
        for catalog in catalogs:
            write_bundle(bundle, direction, catalog)


if __name__ == "__main__":
    main()
