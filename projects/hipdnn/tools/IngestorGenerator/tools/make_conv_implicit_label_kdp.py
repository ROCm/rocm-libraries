#!/usr/bin/env python3
"""Write the label-carried implicit-GEMM KDPs of the gfx950 conv AOT engines.

Input: label files (first token per line, '#' comments) of rocKE implicit-GEMM identities.
Per direction:
  fwd / dgrad  -> <bundle>_ig_<dtype>.kdp.json, one label-carried instance per label
                  (builders/common/convolution_implicit_label.py: instance_id = the label,
                  fields = the engine's spec of the base identity, block_q = ordinal >= 1);
  wgrad        -> <bundle>_ig_<dtype>.kdp.json, the engine's own spec (its spec carries
                  every field these labels set), built by its own builder.
A label whose base instance (fwd/dgrad, full == base) or spec (wgrad) the bundle already
ships is dropped (reported). The KDP header (contract, engine, dispatch) is copied from the
bundle's own implicit KDP, so the existing KDPs stay byte-identical.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

ENGINE_KDP = {
    "fwd": "artifacts/gfx950_conv_fwd_aot_fp16_compv3_plain.kdp.json",
    "dgrad": "artifacts/gfx950_conv_dgrad_aot_fp16_mem.kdp.json",
    "wgrad": "gfx950_conv_wgrad_aot_fp16_implicit.kdp.json",
}
SOURCE = {
    "fwd": (
        "builders/common/convolution_implicit_label.py",
        "build_gfx950_conv_fwd_aot_label",
    ),
    "dgrad": (
        "builders/common/convolution_implicit_label.py",
        "build_gfx950_conv_dgrad_aot_label",
    ),
    "wgrad": (
        "builders/common/convolution_backward_filter.py",
        "build_gfx950_conv_wgrad_aot",
    ),
}


def read_labels(paths):
    """Entries ``label`` or ``label @split_k=N`` (a split-K forward label at degree N)."""
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            tok = line.split()
            degree = 1
            for t in tok[1:]:
                if t.lstrip("@").startswith("split_k="):
                    degree = int(t.lstrip("@").split("=")[1])
            if (tok[0], degree) not in out:
                out.append((tok[0], degree))
    return out


def bundle_kernels(bundle: Path, tag: str = "ig"):
    for f in sorted(bundle.rglob("*.kdp.json")):
        if f"_{tag}_" in f.name:
            continue
        for k in json.loads(f.read_text()).get("kernelDescriptors", []):
            yield k


def ints(spec):
    return {k: (int(v) if isinstance(v, bool) else v) for k, v in spec.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--direction", required=True, choices=sorted(ENGINE_KDP))
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    ap.add_argument(
        "--out", help="output KDP path (default <bundle>/<bundle>_ig_fp16.kdp.json)"
    )
    ap.add_argument("--report", help="json report")
    ap.add_argument(
        "--tag", default="ig", help="catalog tag in the KDP file and kernel names"
    )
    ap.add_argument(
        "--ordinal-base",
        type=int,
        default=0,
        help="first block_q ordinal - 1 (keeps two label catalogs' ordinals apart)",
    )
    ap.add_argument(
        "--split-out",
        help="split-K fwd KDP path (default <bundle>/<bundle>_ig_sk_fp16.kdp.json)",
    )
    ap.add_argument(
        "--split-udd",
        help="the split-C UDD of the bundle (dispatch of the split-K KDP)",
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    from kernels.conv.kernel_identity import KernelIdentity
    import builders.common.convolution_implicit_label as lab
    import builders.common.convolution_forward as cf
    import builders.common.convolution_backward_data as cbd
    import builders.common.convolution_backward_filter as cbf

    d = a.direction
    bundle = Path(a.bundle)
    head = json.loads((bundle / ENGINE_KDP[d]).read_text())
    keys = list(head["kernelDescriptors"][0]["kernel_source"]["spec"])
    bindings = head["provenance"]["specialization_contract"]["consumers"][0]["bindings"]
    if d != "wgrad" and "block_q" not in bindings:
        sys.exit(f"{d}: the KDP contract binds no block_q")
    shipped = {k["metadata"].get("instance_id") for k in bundle_kernels(bundle, a.tag)}
    ued = json.loads(next(bundle.glob("*.ued.json")).read_text())["knobs"]
    his_tuples = {
        tuple(k["metadata"].get(n) for n in ued) for k in bundle_kernels(bundle, a.tag)
    }

    kernels, split_kernels, dropped, dtype = [], [], [], None
    for label, degree in read_labels(a.labels):
        try:
            ident = KernelIdentity.from_label(label)
        except Exception as e:  # noqa: BLE001 - reported, not fatal
            dropped.append((label, f"parse: {e}"[:160]))
            continue
        dtype = dtype or ident.dtype_a
        if ident.dtype_a != dtype:
            dropped.append((label, "dtype differs from the first label's"))
            continue
        if d == "wgrad":
            fields = {f.name for f in dataclasses.fields(cbf.Gfx950ConvWgradAotSpec)}
            if ident.split_k > 1 and not ident.two_stage:
                # The packed 16-bit atomic reduction is not shipped: the label packages
                # its two-stage (fp32 workspace) twin instead.
                ident = KernelIdentity.from_dict(
                    _common.two_stage_twin(ident.to_dict())
                )
            kw = {
                n: getattr(ident, n)
                for n in fields
                if hasattr(ident, n) and n != "layout"
            }
            kw = {k: v for k, v in ints(kw).items() if v is not None}
            kw.update(dtype=ident.dtype_a, instance_id=ident.stable_hash())
            if ident.split_k > 1:
                kw["split_k"] = 2
            spec = cbf.Gfx950ConvWgradAotSpec(**kw)
            ok, why = cbf.supports_gfx950_conv_wgrad_aot(spec)
            if not ok or spec.to_identity() != ident:
                dropped.append((label, why if not ok else "spec does not round-trip"))
                continue
            sd = dataclasses.asdict(spec)
            if spec.instance_id in shipped:
                dropped.append((label, "shipped already"))
                continue
            tup = tuple(sd.get(n) for n in ued)
            if tup in his_tuples:
                dropped.append((label, "enrolled knob tuple taken"))
                continue
            his_tuples.add(tup)
            spec_out = {k: sd[k] for k in keys}
        else:
            ordinal = a.ordinal_base + len(kernels) + len(split_kernels) + 1
            if d == "fwd":
                try:
                    full, base = lab.label_identities(label, "fwd")
                except ValueError as e:
                    dropped.append((label, str(e)[:160]))
                    continue
                if (full.split_k > 1) != (degree > 1):
                    dropped.append(
                        (label, f"split-K label needs a degree > 1 (got {degree})")
                    )
                    continue
                base_spec, why = lab.gfx950_conv_fwd_aot_base_spec(base)
                if base_spec is None:
                    dropped.append((label, why))
                    continue
                spec = dataclasses.replace(
                    base_spec, instance_id=label, block_q=ordinal, split_c=degree
                )
                ok, why = lab.supports_gfx950_conv_fwd_aot_label(spec)
            else:
                full, base = lab.label_identities(label, "dgrad")
                fields = {
                    f.name for f in dataclasses.fields(cbd.Gfx950ConvDgradAotSpec)
                }
                kw = {
                    n: getattr(base, n)
                    for n in fields
                    if hasattr(base, n) and n != "layout"
                }
                kw = {k: v for k, v in ints(kw).items() if v is not None}
                kw.update(dtype=base.dtype_a, instance_id=label, block_q=ordinal)
                spec = cbd.Gfx950ConvDgradAotSpec(**kw)
                base_spec, why = lab.gfx950_conv_dgrad_aot_label_base(spec)
                ok, why = lab.supports_gfx950_conv_dgrad_aot_label(spec)
            if not ok:
                dropped.append((label, why))
                continue
            if full == base and base_spec.instance_id in shipped:
                dropped.append((label, "shipped already (base == label)"))
                continue
            sd = dataclasses.asdict(spec)
            spec_out = {k: sd[k] for k in keys}
            spec_out["block_q"] = ordinal
            if degree > 1:
                spec_out["split_c"] = degree
                key = f"{label}@split_k={degree}"
                src, builder = SOURCE[d]
                split_kernels.append(
                    {
                        "version": "1.1",
                        "id": str(
                            uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, "ig:" + key)
                        ),
                        "name": f"gfx950_conv_{d}_aot_{dtype}_ig_sk_{uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, key).hex[:20]}",
                        "sources": {
                            "conv": {
                                "kind": "rocke",
                                "source": src,
                                "builder": builder,
                                "spec": spec_out,
                            },
                            "reduce": {
                                "kind": "rocke",
                                "source": src,
                                "builder": builder + "_split_reduce",
                                "spec": spec_out,
                            },
                        },
                        "metadata": dict(spec_out),
                        "priority": 0,
                    }
                )
                continue
        name = f"gfx950_conv_{d}_aot_{dtype}_{a.tag}_{uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, label).hex[:20]}"
        src, builder = SOURCE[d]
        kernels.append(
            {
                "version": "1.0",
                "id": str(
                    uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"{a.tag}:" + label)
                ),
                "name": name,
                "kernel_source": {
                    "kind": "rocke",
                    "source": src,
                    "builder": builder,
                    "spec": spec_out,
                },
                "metadata": dict(spec_out),
                "priority": 0,
            }
        )
    kdp_name = f"hipkernel:{bundle.name}_{a.tag}_{dtype}"
    out = dict(head)
    out["id"] = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, kdp_name))
    out["name"] = kdp_name
    out["kernelDescriptors"] = kernels
    path = Path(a.out or bundle / f"{bundle.name}_{a.tag}_{dtype}.kdp.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    rep = {"kdp": str(path), "kernels": len(kernels), "dropped": dropped}
    if split_kernels:
        if not a.split_udd:
            sys.exit("split-K labels need --split-udd")
        udd = json.loads(Path(a.split_udd).read_text())
        sk_name = f"hipkernel:{bundle.name}_ig_sk_{dtype}"
        sk = dict(head)
        sk["id"] = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, sk_name))
        sk["name"] = sk_name
        sk["dispatch"] = udd["id"]
        sk["kernelDescriptors"] = split_kernels
        sk_path = Path(a.split_out or bundle / f"{bundle.name}_ig_sk_{dtype}.kdp.json")
        sk_path.write_text(json.dumps(sk, indent=2) + "\n")
        rep["split_kdp"] = str(sk_path)
        rep["split_kernels"] = len(split_kernels)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    print(
        json.dumps(
            {
                "kdp": str(path),
                "kernels": len(kernels),
                "split_kernels": len(split_kernels),
                "dropped": len(dropped),
            }
        )
    )
    for lbl, why in dropped:
        print("  dropped", lbl, "--", why)


if __name__ == "__main__":
    main()
