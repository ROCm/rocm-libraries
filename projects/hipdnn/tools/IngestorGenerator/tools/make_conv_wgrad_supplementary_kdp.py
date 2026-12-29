#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the supplementary engine-spec packs of the gfx950 wgrad AOT engine.

The bundle's ``artifacts/`` holds, beside the catalog packs written from the instance
lists (``make_conv_wgrad_aot_config.py``) and the label-carried ``*_c2b_*`` packs
(``make_conv_wgrad_label_kdp.py``), three kinds of packs of the engine's own spec
(``builders/common/convolution_backward_filter.py``, ``build_gfx950_conv_wgrad_aot``):

* ``ig``   -- ``<bundle>_ig_<dtype>.kdp.json``: implicit-GEMM instances the catalog does
  not ship;
* ``fx``   -- ``<bundle>_fx_<dtype>.kdp.json``: depthwise direct instances
  (``direct_wgrad_dw`` / ``direct_wgrad_dw_mfma``) the catalog does not ship;
* ``wsst`` -- ``<bundle>_<dtype>_implicit_wsst.kdp.json``: the ws-store two-stage twins
  (``two_stage`` 2) and the reduce helpers of their replica counts. A twin plain-stores
  K-slice ``s`` into slab ``s``, so the engine launches at most ``ws_replicas`` slices.
  The bf16 twins were measured on strided problems only, and the engine's plan
  (``gfx950_conv_wgrad_aot_plan`` / C++ ``instancePlan``) refuses them on a unit-stride
  problem: a bf16 label added here serves strided problems only. A replica count whose
  reduce helper the pack does not list is served by the one in ``<bundle>_<dtype>_implicit``
  (the engine's archive-wide helper lookup, which requires exactly one such helper).

Each is rebuilt from a label file under ``configs/gfx950_conv_wgrad_aot_supplementary/``:
one rocKE ``KernelIdentity`` label per kernel, in pack order (first token per line, ``#``
comments). A kernel's spec is the engine's spec of its identity, its field order the
catalog's for the same variant, its metadata the spec plus ``atomic_16bit_split_k``. Its
id and name follow the pack's scheme (``ig``: ``uuid5("ig:" + label)``; ``fx``:
``uuid5("fx:" + instance_id)``); a line may pin a kernel id (``id=<uuid>``) or name
(``name=<name>``) and a line ``@pack-id <uuid>`` the pack id, which the entries written
before this tool existed do (the ws-store packs, and the ``ig`` two-stage twins of
single-stage split-K labels, whose id and name derive from the label they replaced).
The KDP header (contract, engine, dispatch) is the bundle's own implicit KDP's.

    for pack in ig fx wsst; do for dt in fp16 bf16; do
        python tools/make_conv_wgrad_supplementary_kdp.py --rocke "$ROCKE" \\
            --bundle "$DESC"/rocKE/gfx950_conv_wgrad_aot --pack $pack --dtype $dt \\
            --labels configs/gfx950_conv_wgrad_aot_supplementary/${pack}_${dt}.labels
    done; done

``--check`` compares the written bytes with the bundle's artifact instead of writing it
(exit 1 on a difference). The packs are DVC content: run ``dvc add artifacts`` in the
bundle after writing them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402
from make_conv_wgrad_aot_config import ATOMIC_16BIT_FIELD  # noqa: E402

PACKS = ("ig", "fx", "wsst")
#: Header keys placed after kernelDescriptors, per pack (the shipped packs' layout).
_TRAILING_KEYS = {"ig": ("arch",), "fx": (), "wsst": ()}


def read_label_file(path: Path):
    """``(entries, pack_id)``: ``(label, pins)`` per kernel line, in order (``pins``: the
    line's ``id=`` / ``name=`` values), and the ``@pack-id`` pin (or None)."""
    entries, pack_id = [], None
    for line in path.read_text().splitlines():
        tokens = line.split("#")[0].split()
        if not tokens:
            continue
        if tokens[0] == "@pack-id":
            pack_id = tokens[1]
            continue
        pins = dict(
            t.split("=", 1) for t in tokens[1:] if t.split("=", 1)[0] in ("id", "name")
        )
        entries.append((tokens[0], pins))
    return entries, pack_id


def pack_file(bundle: Path, pack: str, dtype: str) -> str:
    if pack == "wsst":
        return f"{bundle.name}_{dtype}_implicit_wsst.kdp.json"
    return f"{bundle.name}_{pack}_{dtype}.kdp.json"


def engine_spec(label: str):
    """The engine's spec of the identity ``label`` names."""
    import builders.common.convolution_backward_filter as cbf
    from kernels.conv.kernel_identity import KernelIdentity

    ident = KernelIdentity.from_label(label)
    if ident.is_direct:
        fields = cbf.aot_wgrad_direct_instance_fields(ident)
        spec = cbf.Gfx950ConvWgradAotSpec(
            dtype=ident.dtype_a,
            instance_id="0" * 40,
            wave_size=ident.wave_size,
            **fields,
            **{k: v for k, v in cbf._DIRECT_PLACEHOLDERS.items() if k not in fields},
        )
        return dataclasses.replace(spec, instance_id=spec.to_identity().stable_hash())
    names = [f.name for f in dataclasses.fields(cbf.Gfx950ConvWgradAotSpec)]
    kw = {n: getattr(ident, n) for n in names if hasattr(ident, n) and n != "layout"}
    kw = {
        k: (int(v) if isinstance(v, bool) else v)
        for k, v in kw.items()
        if v is not None
    }
    kw.update(dtype=ident.dtype_a, instance_id=ident.stable_hash())
    if ident.split_k > 1:
        kw["split_k"] = 2  # the catalog's split-capable flag, not a degree
    if ident.ws_store:
        kw["two_stage"] = cbf.TWO_STAGE_WS_STORE
    return cbf.Gfx950ConvWgradAotSpec(**kw)


def field_orders(bundle: Path, dtype: str) -> dict:
    """The catalog's spec field order per ``(kernel_family, direct_variant)``."""
    orders = {}
    for part in ("direct", "implicit"):
        kdp = bundle / "artifacts" / f"{bundle.name}_{dtype}_{part}.kdp.json"
        for k in json.loads(kdp.read_text())["kernelDescriptors"]:
            spec = k["kernel_source"]["spec"]
            key = (spec.get("kernel_family"), spec.get("direct_variant"))
            orders.setdefault(key, list(spec))
    return orders


def kernel_name(pack: str, dtype: str, label: str, spec) -> str:
    import make_conv_wgrad_aot_config as cfg

    ns = _common.INSTANCE_UUID_NAMESPACE
    if pack == "ig":
        return f"gfx950_conv_wgrad_aot_{dtype}_ig_{uuid.uuid5(ns, label).hex[:20]}"
    if pack == "fx":
        return f"gfx950_conv_wgrad_aot_fx_{dtype}_{spec.instance_id}"
    template = (
        cfg._DIRECT_VARIANT_NAMES[spec.direct_variant]
        if spec.is_direct or spec.is_helper
        else cfg.IMPLICIT_VARIANT_NAME
    )
    return template.format(arch="gfx950", dtype=dtype, instance_id=spec.instance_id)


def kernel_id(pack: str, label: str, spec) -> str:
    ns = _common.INSTANCE_UUID_NAMESPACE
    if pack == "fx":
        return str(uuid.uuid5(ns, "fx:" + spec.instance_id))
    return str(uuid.uuid5(ns, f"{pack}:" + label))


def build_pack(bundle: Path, pack: str, dtype: str, labels: Path) -> str:
    """The pack's text."""
    import builders.common.convolution_backward_filter as cbf
    import make_conv_wgrad_aot_config as cfg

    entries, pack_id = read_label_file(labels)
    orders = field_orders(bundle, dtype)
    head = json.loads(
        (bundle / "artifacts" / f"{bundle.name}_{dtype}_implicit.kdp.json").read_text()
    )
    kernels = []
    for label, pins in entries:
        spec = engine_spec(label)
        if spec.dtype != dtype:
            raise ValueError(f"{label}: dtype {spec.dtype} is not the pack's {dtype}")
        ok, why = cbf.supports_gfx950_conv_wgrad_aot(spec)
        if not ok:
            raise ValueError(f"{label}: {why}")
        values = {
            k: (int(v) if isinstance(v, bool) else v)
            for k, v in dataclasses.asdict(spec).items()
        }
        order = orders[
            (
                (values.get("kernel_family"), values.get("direct_variant"))
                if spec.is_direct or spec.is_helper
                else (None, None)
            )
        ]
        sd = {k: values[k] for k in order}
        kernels.append(
            {
                "version": "1.0",
                "id": pins.get("id") or kernel_id(pack, label, spec),
                "name": pins.get("name") or kernel_name(pack, dtype, label, spec),
                "kernel_source": {
                    "kind": "rocke",
                    "source": cfg.ADAPTER_SOURCE,
                    "builder": "build_gfx950_conv_wgrad_aot",
                    "spec": sd,
                },
                "metadata": {**sd, ATOMIC_16BIT_FIELD: cfg.atomic_16bit_split_k(spec)},
                "priority": 0,
            }
        )
    name = "hipkernel:" + pack_file(bundle, pack, dtype)[: -len(".kdp.json")]
    out = {}
    for key, value in head.items():
        if key == "kernelDescriptors" or key in _TRAILING_KEYS[pack]:
            continue
        out[key] = value
    out["id"] = pack_id or str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))
    out["name"] = name
    out["kernelDescriptors"] = kernels
    for key in _TRAILING_KEYS[pack]:
        if key in head:
            out[key] = head[key]
    return json.dumps(out, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--pack", choices=PACKS, required=True)
    ap.add_argument("--dtype", choices=("fp16", "bf16"), required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, help="default: the bundle's artifacts/ dir")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare with the bundle's artifact instead of writing",
    )
    a = ap.parse_args(argv)
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    text = build_pack(a.bundle, a.pack, a.dtype, a.labels)
    target = a.bundle / "artifacts" / pack_file(a.bundle, a.pack, a.dtype)
    if a.check:
        if target.read_text() != text:
            print(f"{target.name}: differs from its labels", file=sys.stderr)
            return 1
        print(f"{target.name}: reproduced")
        return 0
    path = (a.out_dir or target.parent) / target.name
    path.write_text(text)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
