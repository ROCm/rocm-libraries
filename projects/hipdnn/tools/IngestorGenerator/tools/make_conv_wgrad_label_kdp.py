#!/usr/bin/env python3
"""Write the label-carried direct KDPs of the gfx950 wgrad AOT engine.

Input: label files (first token per line, '#' comments) of rocKE tiled / gather /
grouped-MFMA wgrad identities (builders/common/convolution_wgrad_label.py). Per dtype:
<bundle>/artifacts/<bundle>_c2b_<dtype>.kdp.json (the bundle's KDPs are DVC content;
run ``dvc add artifacts`` in the bundle after it) with

* one label-carried instance per label (instance_id = the label, fields = the engine's
  spec of its base identity, threads = a catalog ordinal >= 1);
* the helpers those instances launch, in the same pack (the engine looks helpers up per
  pack): the tap folds (gather / grouped MFMA), the fp32 cast (tiled without dw16 / pk16 /
  slab) and the slab folds (slab, slices 2 and 8), each with a pack-unique symbol.

--mirror adds the bf16 (fp16) twin of every label (pk16 stays fp16 only). A label whose
base is already shipped by the bundle with nothing label-carried is dropped (reported).
The KDP header (contract, engine, dispatch) is the bundle's own direct KDP's, so the
existing KDPs stay byte-identical.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = (
    "builders/common/convolution_wgrad_label.py",
    "build_gfx950_conv_wgrad_aot_c2b",
)


def read_labels(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line and line.split()[0] not in out:
                out.append(line.split()[0])
    return out


def mirror(label):
    for a, b in (("-fp16-", "-bf16-"), ("-bf16-", "-fp16-")):
        if a in label:
            return label.replace(a, b)
    return label


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--out-dir", help="default: the bundle's artifacts/ dir")
    ap.add_argument("--report")
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_backward_filter as cbf
    import builders.common.convolution_wgrad_label as lab

    bundle = Path(a.bundle)
    # The bundle's KDPs live in its DVC output artifacts/ (descriptors/README.md).
    kdps = bundle / "artifacts"
    his = {}
    for dt in ("fp16", "bf16"):
        his[dt] = json.loads(
            (kdps / f"{bundle.name}_{dt}_direct.kdp.json").read_text()
        )
    shipped = set()
    for f in kdps.glob("*.kdp.json"):
        if "_c2b_" in f.name:
            continue
        for k in json.loads(f.read_text()).get("kernelDescriptors", []):
            shipped.add((k["metadata"].get("dtype"), k["metadata"].get("instance_id")))

    labels = read_labels(a.labels)
    if a.mirror:
        labels = labels + [mirror(l) for l in labels if mirror(l) not in labels]
    per_dtype: dict[str, list] = {"fp16": [], "bf16": []}
    dropped = []
    ordinal = 0
    for label in labels:
        try:
            base = lab.base_spec(label)
        except Exception as e:  # noqa: BLE001 - reported
            dropped.append((label, f"{type(e).__name__}: {e}"[:200]))
            continue
        if not lab.carried(label) and (base.dtype, base.instance_id) in shipped:
            dropped.append((label, "base shipped already"))
            continue
        spec = lab.label_spec(label, ordinal + 1)
        ok, why = lab.supports_gfx950_conv_wgrad_aot_c2b(spec)
        if not ok:
            dropped.append((label, why))
            continue
        ordinal += 1
        per_dtype[spec.dtype].append(spec)

    written = {}
    for dt, specs in per_dtype.items():
        if not specs:
            continue
        helpers = []
        taps = sorted(
            {
                cbf.gfx950_conv_wgrad_aot_fold_fields(s)["taps"]
                for s in specs
                if s.is_folded
            }
        )
        casts = any(
            s.direct_variant == cbf.DIRECT_VARIANT_WGRAD_TILED
            and not s.dw16
            and not lab.carried(s.instance_id)
            for s in specs
        )
        slabs = any(lab.carried(s.instance_id).get("slab") for s in specs)
        for k in his[dt]["kernelDescriptors"]:
            m = k["metadata"]
            if m["kernel_family"] != cbf.KERNEL_FAMILY_WGRAD_HELPER:
                continue
            if (
                m["direct_variant"] == cbf.HELPER_VARIANT_FOLD and m.get("taps") in taps
            ) or (
                casts
                and m["direct_variant"] == cbf.HELPER_VARIANT_WGRAD_REDUCE
                and m.get("reduce_ws_replicas") == 1
            ):
                fields = {
                    f.name for f in dataclasses.fields(cbf.Gfx950ConvWgradAotSpec)
                }
                helpers.append(
                    cbf.Gfx950ConvWgradAotSpec(
                        **{
                            n: v
                            for n, v in k["kernel_source"]["spec"].items()
                            if n in fields
                        }
                    )
                )
        missing = set(taps) - {
            h.taps for h in helpers if h.direct_variant == cbf.HELPER_VARIANT_FOLD
        }
        if missing:
            sys.exit(f"{dt}: no fold helper for taps {sorted(missing)} in the bundle")
        if slabs:
            flavor = cbf.PACKAGED_LLVM_FLAVOR
            for sl in (2, 8):
                fl = lab.slab_fold_label(dt, sl, flavor)
                h = dataclasses.replace(
                    cbf.Gfx950ConvWgradAotSpec(
                        dtype=dt,
                        wave_size=64,
                        instance_id=fl,
                        **cbf._DIRECT_PLACEHOLDERS,
                    ),
                    kernel_family=cbf.KERNEL_FAMILY_WGRAD_HELPER,
                    direct_variant=cbf.HELPER_VARIANT_FOLD,
                    taps=sl,
                )
                helpers.append(h)
        kernels = []
        for h in range(len(helpers)):
            ordinal += 1
            helpers[h] = dataclasses.replace(helpers[h], threads=ordinal)
        for s in specs + helpers:
            ok, why = lab.supports_gfx950_conv_wgrad_aot_c2b(s)
            if not ok:
                sys.exit(f"helper/instance refused: {s.instance_id}: {why}")
            sd = {
                k: (int(v) if isinstance(v, bool) else v)
                for k, v in dataclasses.asdict(s).items()
            }
            key = f"c2b:{dt}:{s.instance_id}:{s.taps}:{s.reduce_ws_replicas}"
            kernels.append(
                {
                    "version": "1.0",
                    "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, key)),
                    "name": f"gfx950_conv_wgrad_aot_{dt}_c2b_{uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, key).hex[:20]}",
                    "kernel_source": {
                        "kind": "rocke",
                        "source": SOURCE[0],
                        "builder": SOURCE[1],
                        "spec": sd,
                    },
                    "metadata": dict(sd),
                    "priority": 0,
                }
            )
        name = f"hipkernel:{bundle.name}_c2b_{dt}"
        out = {k: v for k, v in his[dt].items() if k != "kernelDescriptors"}
        out["id"] = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))
        out["name"] = name
        out["kernelDescriptors"] = kernels
        path = Path(a.out_dir or kdps) / f"{bundle.name}_c2b_{dt}.kdp.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        written[dt] = {
            "kdp": str(path),
            "instances": len(specs),
            "helpers": len(helpers),
        }
    rep = {"written": written, "dropped": dropped}
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps(written))
    for lbl, why in dropped:
        print("  dropped", lbl, "--", why)


if __name__ == "__main__":
    main()
