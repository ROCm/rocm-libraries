#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the label-carried implicit-GEMM KDPs of the gfx950 conv AOT engines.

Input: label files (first token per line, '#' comments) of rocKE implicit-GEMM identities;
a forward split-K label is written ``label @split_k=N`` (its launch degree). All labels of
one run share a dtype. Per direction:
  fwd / dgrad  -> <bundle>_ig_<dtype>.kdp.json, one label-carried instance per label
                  (builders/common/convolution_implicit_label.py: instance_id = the label,
                  fields = the engine's spec of the base identity, block_q = ordinal >= 1);
                  fwd split-K labels -> <bundle>_ig_sk_<dtype>.kdp.json (sources conv and
                  reduce), dispatched by --split-udd;
  wgrad        -> <bundle>_ig_<dtype>.kdp.json, the engine's own spec (its spec carries
                  every field these labels set), built by its own builder.
A label whose base instance (fwd/dgrad, full == base) or spec (wgrad) the bundle already
ships is dropped (reported). The KDP header (contract, engine, dispatch) is copied from the
bundle's own implicit KDP, so the existing KDPs stay byte-identical. Every label is checked
before the first pack is written; a run that keeps no label writes nothing and fails.

The packs go to the bundle's artifacts/ (DVC content: run `dvc add artifacts` after). A rerun keeps the ordinals and the order of the instances those packs hold, and a
new label takes an ordinal past every one in use (conv_label_kdp_common.Kept; --renumber
numbers every label afresh).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common
import conv_label_kdp_common as _native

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
    out = []  # (label, degree)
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


def kernel_key(desc):
    """A kernel of the implicit packs: its label and its split-K degree (1: none)."""
    md = desc["metadata"]
    return md.get("instance_id"), int(md.get("split_c", 1) or 1)


def bundle_kernels(bundle: Path):
    for f in sorted(bundle.rglob("*.kdp.json")):
        if "_ig_" in f.name:
            continue
        for k in json.loads(f.read_text()).get("kernelDescriptors", []):
            yield k


def ints(spec):
    return {k: (int(v) if isinstance(v, bool) else v) for k, v in spec.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--direction", required=True, choices=sorted(ENGINE_KDP))
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument(
        "--rocke",
        type=Path,
        default=_native.DEFAULT_ROCKE_ROOT,
        help="rocke dir (library + platform/python)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write the packs here (default: the bundle's artifacts/)",
    )
    ap.add_argument(
        "--renumber",
        action="store_true",
        help="number every label afresh instead of keeping the ordinals and order of "
        "the packs this run rewrites",
    )
    ap.add_argument("--report", help="json report")
    ap.add_argument(
        "--split-udd",
        help="the split-C UDD of the bundle (dispatch of the split-K KDP)",
    )
    a = ap.parse_args(argv)
    _common.bind_rocke(a.rocke)
    from kernels.conv.kernel_identity import KernelIdentity
    import builders.common.convolution_implicit_label as lab
    import builders.common.convolution_forward as cf
    import builders.common.convolution_backward_data as cbd
    import builders.common.convolution_backward_filter as cbf

    d = a.direction
    bundle = Path(a.bundle)
    _native.check_dvc_outputs(bundle)
    entries = read_labels(a.labels)
    if d != "fwd":
        split = [label for label, degree in entries if degree > 1]
        if split:
            ap.error(
                f"@split_k is a forward label's launch degree; --direction {d} has no "
                f"split-K pack: {split[0]}"
            )
    if any(degree > 1 for _, degree in entries) and not a.split_udd:
        ap.error("split-K labels need --split-udd")
    head = json.loads((bundle / ENGINE_KDP[d]).read_text())
    keys = list(head["kernelDescriptors"][0]["kernel_source"]["spec"])
    bindings = head["provenance"]["specialization_contract"]["consumers"][0]["bindings"]
    if d != "wgrad" and "block_q" not in bindings:
        sys.exit(f"{d}: the KDP contract binds no block_q")
    shipped = {k["metadata"].get("instance_id") for k in bundle_kernels(bundle)}
    ued = json.loads(next(bundle.glob("*.ued.json")).read_text())["knobs"]
    his_tuples = {
        tuple(k["metadata"].get(n) for n in ued) for k in bundle_kernels(bundle)
    }

    dtype = None
    for label, _ in entries:
        try:
            dtype = KernelIdentity.from_label(label).dtype_a
            break
        except Exception:  # noqa: BLE001 - reported below
            continue
    if dtype is None:
        ap.error("no label parses")
    path = _native.pack_path(bundle, f"{bundle.name}_ig_{dtype}.kdp.json", a.out_dir)
    sk_path = _native.pack_path(
        bundle, f"{bundle.name}_ig_sk_{dtype}.kdp.json", a.out_dir
    )
    kept = _native.Kept(
        [path, sk_path], "block_q", renumber=a.renumber or d == "wgrad", key=kernel_key
    )
    used = set(kept.ordinals.values())

    kernels, split_kernels, dropped = [], [], []
    for label, degree in entries:
        try:
            ident = KernelIdentity.from_label(label)
        except Exception as e:  # noqa: BLE001 - reported, not fatal
            dropped.append((label, f"parse: {e}"[:160]))
            continue
        if ident.dtype_a != dtype:
            dropped.append((label, "dtype differs from the first label's"))
            continue
        if d == "wgrad":
            fields = {f.name for f in dataclasses.fields(cbf.Gfx950ConvWgradAotSpec)}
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
            ordinal = kept.ordinals.get((label, degree))
            if ordinal is None:
                ordinal = max(used | {0}) + 1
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
                try:
                    full, base = lab.label_identities(label, "dgrad")
                except ValueError as e:
                    dropped.append((label, str(e)[:160]))
                    continue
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
            used.add(ordinal)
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
        name = f"gfx950_conv_{d}_aot_{dtype}_ig_{uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, label).hex[:20]}"
        src, builder = SOURCE[d]
        kernels.append(
            {
                "version": "1.0",
                "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, "ig:" + label)),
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
    if not kernels and not split_kernels:
        sys.exit(f"no label was kept ({len(dropped)} dropped): nothing to write")
    kernels = kept.sorted(path.name, kernels, kernel_key)
    split_kernels = kept.sorted(sk_path.name, split_kernels, kernel_key)

    def pack(file_path, descriptors, dispatch=None):
        name = f"hipkernel:{file_path.name.removesuffix('.kdp.json')}"
        out = dict(head)
        out["id"] = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))
        out["name"] = name
        if dispatch is not None:
            out["dispatch"] = dispatch
        out["kernelDescriptors"] = descriptors
        return out

    rep = {"dropped": dropped}
    for file_path, descriptors, dispatch in (
        (path, kernels, None),
        (
            sk_path,
            split_kernels,
            json.loads(Path(a.split_udd).read_text())["id"] if a.split_udd else None,
        ),
    ):
        if descriptors:
            _native.write_json(file_path, pack(file_path, descriptors, dispatch))
        elif file_path.exists():
            file_path.unlink()
    rep.update(
        kdp=str(path),
        kernels=len(kernels),
        split_kdp=str(sk_path),
        split_kernels=len(split_kernels),
    )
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
