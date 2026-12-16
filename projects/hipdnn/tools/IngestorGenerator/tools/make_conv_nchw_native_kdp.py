#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCHW packs of a gfx950 conv AOT engine.

The engines ``hipkernel:Gfx950Conv{Fwd,Dgrad,Wgrad}Aot`` serve NCHW graphs by
transposing their operands around NHWC kernels. This tool adds rocKE's
native-NCHW direct kernels next to those plans, as KDPs in the engine's bundle
directory (beside ``<bundle>_nchw_transpose.kdp.json``), without touching any
existing descriptor: the engine's KMD, UED, UDDs and every existing KDP stay
byte-identical.

Input: rocKE ``KernelIdentity`` labels (one per line, ``#`` comments), for
example the winners of a profile. Each label is taken as is and with its other
16-bit dtype (``--mirror``); a label the rocKE adapter cannot package
(``nchw_native_label_reason`` in
``rocke/library/builders/common/convolution_nchw_native.py``) is dropped and
listed. Output, in ``--bundle``:

* ``<bundle>_nchw_native_<dtype>.kdp.json``: single-launch instances, dispatched
  by the engine's main UDD;
* ``<bundle>_nchw_native_split_c_<dtype>.kdp.json``: split-C forward instances, whose
  ``sources`` are ``conv`` and ``reduce``, dispatched by ``--split-c-udd``.

Each kernel's ``instance_id`` is the label; its id is uuid5 of the label (the
namespace of ``make_conv_aot_config.py``). ``layout`` is ``NCHW`` and
``kernel_family`` 2 (native NCHW). Every other KMD field is matcher-only: its
KMD default, the identity's caps and the spec's resolved tiles where the KMD has
a field of that meaning (ranking features only; the engine reads the label).
String fields keep values the engine's trained ranker knows, so it can still
rank a catalog holding these kernels. When two instances would share every UED
knob (``enumerateCandidates`` refuses that), ``--ordinal-field`` tells them
apart.

    python tools/make_conv_nchw_native_kdp.py --rocke-root "$ROCKE" \\
        --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot --direction fwd \\
        --labels fwd_native_labels.txt --labels extra.txt --mirror
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

#: rocKE in this checkout (tools/ -> repository root -> dnn-providers).
DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5] / "dnn-providers" / "hip-kernel-provider" / "rocke"
)
NATIVE_SOURCE = "builders/common/convolution_nchw_native.py"
NATIVE_BUILDER = "build_gfx950_conv_nchw_native_aot"
SPLIT_REDUCE_BUILDER = "build_gfx950_conv_nchw_native_aot_split_reduce"
#: Multi-launch recipes (``<recipe>:<label>`` instance ids): their launches in order,
#: each the builder of that launch ("" = the label's own kernel).
RECIPE_LAUNCHES = {
    "pw": (("subsample", "build_gfx950_conv_nchw_native_aot_subsample2"), ("conv", "")),
}
RECIPE_LAUNCHES["dpw"] = (
    ("conv", ""),
    ("scatter", "build_gfx950_conv_nchw_native_aot_scatter2"),
)
#: The backward-weight multi-launch packs. "fold" is not an instance_id prefix: every
#: depthwise / patch wgrad instance (WGRAD_FOLDED) runs its pass into fp32 partial
#: slots and the fold into the 16-bit dW.
RECIPE_LAUNCHES.update(
    {
        "pwf": RECIPE_LAUNCHES["pw"],
        "stem": (
            ("split", "build_gfx950_conv_nchw_native_aot_stem_phase_split"),
            ("conv", ""),
            ("gather", "build_gfx950_conv_nchw_native_aot_stem_gather"),
        ),
        "fold": (("conv", ""), ("fold", "build_gfx950_conv_nchw_native_aot_wgrad_fold")),
    }
)
#: Two-stage dense wgrad (``two_stage`` label knob): the main kernel adds into an fp32
#: workspace and a ``cast`` launch writes dW. Its pack is the recipe's (the instance_id
#: prefix stays ``pw:`` / ``pwf:`` / ``stem:`` or none) with the cast added, in a pack
#: of its own (``<recipe>ts``, "ts" for a plain label) and its own dispatch.
WGRAD_CAST_LAUNCH = ("cast", "build_gfx950_conv_nchw_native_aot_wgrad_cast")
TWO_STAGE_KNOB = "two_stage"
RECIPE_LAUNCHES.update(
    {
        "ts": (("conv", ""), WGRAD_CAST_LAUNCH),
        "pwts": RECIPE_LAUNCHES["pw"] + (WGRAD_CAST_LAUNCH,),
        "pwfts": RECIPE_LAUNCHES["pw"] + (WGRAD_CAST_LAUNCH,),
        "stemts": RECIPE_LAUNCHES["stem"][:2] + (WGRAD_CAST_LAUNCH,) + RECIPE_LAUNCHES["stem"][2:],
    }
)


def two_stage_twin(identity):
    """``identity`` with the ``two_stage`` knob set (its fp32-workspace binary)."""
    from dataclasses import replace as _replace

    knobs = json.loads(identity.knobs) if identity.knobs else {}
    knobs[TWO_STAGE_KNOB] = True
    return _replace(identity, knobs=json.dumps(knobs, sort_keys=True))


def is_two_stage(identity) -> bool:
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    return identity.algorithm == "direct_nchw_wgrad" and bool(knobs.get(TWO_STAGE_KNOB))
#: The algorithm whose instances also take a launch-time split (the wgrad split
#: kernarg): one catalog entry per (instance_id, split), the split in ``split_k``.
SPLIT_ALGORITHM = "direct_nchw_wgrad"
SPLIT_FIELD = "split_k"
#: rocKE's split caps (_STEM_MAX_SPLIT in conv_direct_nchw_stem_wgrad.py: the phase
#: binaries' 16-bit atomics past this many partials leave the verify tolerance).
STEM_MAX_SPLIT = {"fp16": 1024, "bf16": 128}
#: The spec fields the builder reads (Gfx950ConvNchwNativeAotSpec), bound to the KMD
#: fields of the same name; every other KMD field is matcher-only.
SPEC_FIELDS = ("instance_id", "dtype", "wave_size", "layout", "kernel_family")
KERNEL_FAMILY_NATIVE_NCHW = 2
DIRECTIONS = {"fwd": "direct_fwd", "dgrad": "direct_dgrad", "wgrad": "direct_wgrad"}
#: rocKE algorithms the engines do not package although the adapter can build them:
#: Winograd (``direct_nchw_wino23``) leaves the fwd/dgrad engines (its numerics differ
#: from a direct convolution's); the kernel stays in rocKE for a separate engine.
NOT_PACKAGED_ALGORITHMS = {"direct_nchw_wino23": "Winograd is not packaged in these engines"}


def foreign_direction_ok(direction: str, recipe: str, identity) -> bool:
    """Whether an engine of ``direction`` packages ``identity`` of another cache
    direction: the dgrad engine runs forward kernels as the stride-1 dgrad (the
    fused Winograd with ``flip``) and in its ``dpw:`` recipe."""
    if direction != "dgrad" or identity.direction != "direct_fwd":
        return False
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    return recipe == "dpw" or (
        not recipe and identity.algorithm == "direct_nchw_wino23" and bool(knobs.get("flip"))
    )


#: Fixed metadata of every native instance, where the KMD has the field: placeholder
#: values the engine's other families also use (and its ranker knows).
FIXED = {
    "layout": "NCHW",
    "kernel_family": KERNEL_FAMILY_NATIVE_NCHW,
    "direct_variant": "none",
    "pipeline": "direct",
    "epilogue": "direct",
    "atom": "none",
    "wave_size": 64,
}


def _int(value) -> int:
    return int(value) if not isinstance(value, bool) else int(value)


def ranking_fields(identity, spec) -> dict:
    """KMD values of the identity's caps and of the spec's resolved tiles (by meaning)."""
    fields = {
        "filter_h": identity.filter_h,
        "filter_w": identity.filter_w,
        "stride_h": identity.stride_h,
        "stride_w": identity.stride_w,
        "pad_h": identity.pad_h,
        "pad_w": identity.pad_w,
        "dilation_h": identity.dilation_h,
        "dilation_w": identity.dilation_w,
        "cpg": identity.cpg,
        "kpg": identity.kpg,
    }
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    fields["grouped"] = int(bool(knobs.get("grouped") or knobs.get("grp")))
    for kmd_name, spec_names in (
        ("tile_h", ("tile_i", "tile_h")),
        ("tile_w", ("tile_j", "tile_w")),
        ("tile_k_out", ("tile_k",)),
        ("ck", ("ck",)),
        ("waves_m", ("waves_m",)),
        ("waves_n", ("waves_n",)),
        ("split_c", ("split_c",)),
        ("waves_per_eu", ("waves_per_eu",)),
    ):
        for name in spec_names:
            value = getattr(spec, name, None)
            if isinstance(value, (int, bool)):
                fields[kmd_name] = _int(value)
                break
    return fields


def read_labels(paths) -> list:
    labels = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                labels.append(line.split()[0])
    return labels


def read_splits(path) -> dict:
    """label -> sorted split degrees, from a ``*_native_labels_meta.tsv`` (columns
    label ... splits_seen, e.g. ``{'split=32': 2, 'split=64': 1}``)."""
    out = {}
    lines = Path(path).read_text().splitlines()
    head = lines[0].split("\t")
    col = head.index("splits_seen")
    for line in lines[1:]:
        cols = line.split("\t")
        seen = [int(x) for x in re.findall(r"split=(\d+)", cols[col])]
        if seen:
            out[cols[0]] = sorted(set(seen))
    return out


def load_bundle(bundle: Path) -> dict:
    name = bundle.name
    read = lambda suffix: json.loads((bundle / f"{name}{suffix}").read_text())  # noqa: E731
    out = {"name": name, "kmd": read(".kmd.json"), "ued": read(".ued.json"), "udd": read(".udd.json")}
    umds = sorted(bundle.glob("*.umd.json"))
    out["umds"] = [json.loads(p.read_text()) for p in umds]
    vocab = {}
    for model in sorted(bundle.glob("heuristics/**/heuristic.uhd.json")):
        for key, codes in json.loads(model.read_text()).get("categorical_encoding", {}).items():
            vocab.setdefault(key.removeprefix("$kernel."), []).append(set(codes))
    out["vocab"] = vocab
    return out


def complete(metadata: dict, kmd: dict) -> dict:
    """``metadata`` over every KMD field, in KMD order; a missing field takes its default."""
    out = {}
    for field in kmd["fields"]:
        name = field["name"]
        if name in metadata:
            out[name] = metadata[name]
        elif "default_value" in field:
            out[name] = field["default_value"]
        else:
            out[name] = "" if field["type"] == "string" else 0
    return out


def contract(engine_id: str, kmd: dict) -> dict:
    names = [f["name"] for f in kmd["fields"]]
    bound = [n for n in names if n in SPEC_FIELDS]
    return {
        "specialization_contract": {
            "schema_version": 1,
            "consumers": [
                {
                    "engine_id": engine_id,
                    "kmd_id": kmd["id"],
                    "metadata_fields": bound,
                    "matcher_only_fields": [n for n in names if n not in SPEC_FIELDS],
                    "bindings": {n: {"field": n} for n in bound},
                    "vocabulary": {},
                }
            ],
        }
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=DEFAULT_ROCKE_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--direction", choices=sorted(DIRECTIONS), required=True)
    parser.add_argument("--labels", action="append", required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--split-c-udd", type=Path, default=None)
    parser.add_argument(
        "--recipe-udd",
        action="append",
        default=[],
        metavar="RECIPE=UDD",
        help="dispatch of a multi-launch recipe's pack, e.g. pw=<bundle>/<bundle>_nchw_pw.udd.json",
    )
    parser.add_argument("--ordinal-field", default="block_q")
    parser.add_argument(
        "--splits",
        type=Path,
        default=None,
        help="wgrad: a *_native_labels_meta.tsv whose splits_seen column gives each "
        "label's split degrees (a bf16 mirror takes its fp16 label's)",
    )
    parser.add_argument(
        "--default-splits",
        default="8,32,128",
        help="wgrad: the split degrees of a label --splits does not list",
    )
    parser.add_argument(
        "--single-udd",
        type=Path,
        default=None,
        help="dispatch of the single-launch native pack (default: the engine's main UDD)",
    )
    parser.add_argument(
        "--wgrad-two-stage",
        action="store_true",
        help="wgrad: write every direct_nchw_wgrad entry of split > 1 as its two-stage "
        "twin (the label with two_stage=true, fp32 workspace + cast) instead of the "
        "single-stage 16-bit-atomic form; split-1 entries stay as they are",
    )
    parser.add_argument(
        "--wgrad-two-stage-tail",
        action="store_true",
        help="wgrad (with --wgrad-two-stage): also write a split-1 entry whose kernel is a "
        "w_tail binary as its two-stage twin: the odd-extent end fix adds a second "
        "16-bit partial to dW after the epilogue, which leaves the accumulation-aware "
        "tolerance (every row with W or Wo odd), the fp32 workspace form does not",
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_nchw_native as native
    from kernels.conv.kernel_identity import KernelIdentity

    bundle = load_bundle(args.bundle)
    kmd, ued = bundle["kmd"], bundle["ued"]
    kmd_names = {f["name"] for f in kmd["fields"]}
    kmd_types = {f["name"]: f["type"] for f in kmd["fields"]}
    if args.ordinal_field not in ued["knobs"] or kmd_types.get(args.ordinal_field) != "int":
        parser.error(f"--ordinal-field {args.ordinal_field} is not an int knob of the UED")
    umd = [u for u in bundle["umds"] if u.get("scope") == "kernel"]
    if len(umd) != 1:
        parser.error("the bundle must hold exactly one kernel-scope UMD")

    requested = read_labels(args.labels)
    wanted = list(dict.fromkeys(requested))
    if args.mirror:
        mirrors = [native.mirror_label(label) for label in wanted]
        wanted = list(dict.fromkeys(wanted + mirrors))
    dropped, kept = {}, []
    for instance_id in wanted:
        recipe, label = native.split_recipe(instance_id)
        why = native.nchw_native_label_reason(instance_id)
        identity = KernelIdentity.from_label(label) if why is None else None
        if (
            why is None
            and identity.direction != DIRECTIONS[args.direction]
            and not foreign_direction_ok(args.direction, recipe, identity)
        ):
            why = f"direction {identity.direction} is not {DIRECTIONS[args.direction]}"
        if why is None and identity.algorithm in NOT_PACKAGED_ALGORITHMS:
            why = NOT_PACKAGED_ALGORITHMS[identity.algorithm]
        if why is None and recipe and recipe not in RECIPE_LAUNCHES:
            why = f"recipe {recipe} has no launch list here"
        if why is None:
            kept.append((instance_id, recipe, identity))
        else:
            dropped[instance_id] = why
    kept.sort(key=lambda entry: entry[0])
    recipe_udds = {}
    for item in args.recipe_udd:
        name, _, path = item.partition("=")
        recipe_udds[name] = json.loads(Path(path).read_text())

    single, split = [], []
    recipes = collections.defaultdict(list)
    tuples = collections.defaultdict(list)
    split_table = read_splits(args.splits) if args.splits else {}
    default_splits = [int(x) for x in args.default_splits.split(",") if x]

    def splits_of(instance_id, recipe, identity):
        """The split degrees of a split instance ([None] for any other)."""
        if identity.algorithm != SPLIT_ALGORITHM:
            return [None]
        label = identity.label()
        seen = split_table.get(label) or split_table.get(native.split_recipe(
            native.mirror_label(label))[1]) or default_splits
        if recipe == "stem":
            seen = sorted({min(s, STEM_MAX_SPLIT[identity.dtype_a]) for s in seen})
        return seen

    expanded = []
    for instance_id, recipe, identity in kept:
        for split_degree in splits_of(instance_id, recipe, identity):
            if (
                args.wgrad_two_stage
                and identity.algorithm == SPLIT_ALGORITHM
                and split_degree is not None
                and not is_two_stage(identity)
                and (
                    split_degree > 1
                    or (
                        args.wgrad_two_stage_tail
                        and not recipe
                        and getattr(native.probe_spec(instance_id), "w_tail", False)
                    )
                )
            ):
                twin = two_stage_twin(identity)
                twin_id = f"{recipe}:{twin.label()}" if recipe else twin.label()
                expanded.append((twin_id, recipe, twin, split_degree))
                continue
            expanded.append((instance_id, recipe, identity, split_degree))
    for instance_id, recipe, identity, split_degree in expanded:
        label = identity.label()
        spec = native.probe_spec(instance_id)
        metadata = {**ranking_fields(identity, spec), **FIXED}
        metadata.update(dtype=identity.dtype_a, instance_id=instance_id)
        if split_degree is not None:
            metadata[SPLIT_FIELD] = split_degree
        if not recipe and identity.algorithm in getattr(native, "WGRAD_FOLDED", ()):
            recipe = "fold"
        if is_two_stage(identity):
            # The fp32-workspace form: its own pack (the recipe's launches + cast).
            metadata[TWO_STAGE_KNOB] = 1
            recipe = f"{recipe}ts"
        metadata = complete({k: v for k, v in metadata.items() if k in kmd_names}, kmd)
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(f"{label}: {name}={value!r} is unknown to the engine's ranker")
        is_split = getattr(spec, "split_c", 1) > 1 and identity.algorithm in (
            "direct_nchw_fwd",
            "direct_nchw_dgrad_fprop",
        )
        entry = {
            "identity": identity,
            "metadata": metadata,
            "split": is_split,
            "recipe": recipe,
            "key": instance_id if split_degree is None else f"{instance_id}@split={split_degree}",
        }
        if recipe:
            if is_split:
                raise SystemExit(f"{instance_id}: a recipe instance cannot be split-C")
            recipes[recipe].append(entry)
        else:
            (split if is_split else single).append(entry)
        tuples[tuple(metadata[k] for k in ued["knobs"])].append(entry)
    for group in tuples.values():
        if len(group) > 1:
            for ordinal, entry in enumerate(group, start=1):
                entry["metadata"][args.ordinal_field] = ordinal
    every = single + split + [e for group in recipes.values() for e in group]
    final = collections.Counter(tuple(e["metadata"][k] for k in ued["knobs"]) for e in every)
    if any(n > 1 for n in final.values()):
        raise SystemExit("knob tuples still collide after the ordinal")

    engine_id = ued["id"]
    split_udd = None
    if split:
        if args.split_c_udd is None:
            parser.error("split-C instances need --split-c-udd")
        split_udd = json.loads(args.split_c_udd.read_text())

    def source(builder, spec_dict):
        return {"kind": "rocke", "source": NATIVE_SOURCE, "builder": builder, "spec": spec_dict}

    def descriptor(entry):
        md = entry["metadata"]
        label = entry["key"]  # the instance_id, and the split of a split instance
        spec_dict = {name: md[name] for name in SPEC_FIELDS}
        digest = hashlib.sha1(label.encode()).hexdigest()[:20]
        multi = entry["split"] or entry["recipe"]
        body = {
            "version": "1.1" if multi else "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, label)),
            "name": f"{bundle['name']}_nchw_native_{md['dtype']}_{digest}",
        }
        if entry["recipe"]:
            body["sources"] = {
                launch: source(builder or NATIVE_BUILDER, spec_dict)
                for launch, builder in RECIPE_LAUNCHES[entry["recipe"]]
            }
        elif entry["split"]:
            body["sources"] = {
                "conv": source(NATIVE_BUILDER, spec_dict),
                "reduce": source(SPLIT_REDUCE_BUILDER, spec_dict),
            }
        else:
            body["kernel_source"] = source(NATIVE_BUILDER, spec_dict)
        body["metadata"] = md
        body["priority"] = 0
        return body

    def write(suffix, entries, dispatch_id):
        path = args.bundle / f"{bundle['name']}{suffix}.kdp.json"
        if not entries:
            if path.exists():
                path.unlink()
            return None
        name = f"hipkernel:{bundle['name']}{suffix}"
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [umd[0]["id"]],
            "engine": engine_id,
            "dispatch": dispatch_id,
            "provenance": contract(engine_id, kmd),
            "kernelDescriptors": [descriptor(e) for e in entries],
            "arch": ["gfx950"],
        }
        with open(path, "w", newline="\n") as stream:
            json.dump(kdp, stream, indent=2)
            stream.write("\n")
        return path

    for stale in args.bundle.glob(f"{bundle['name']}_nchw_native*.kdp.json"):
        stale.unlink()
    # One pack per dtype and launch count keeps each file well below 1 MB.
    for dtype in ("fp16", "bf16"):
        of = lambda entries: [e for e in entries if e["metadata"]["dtype"] == dtype]  # noqa: E731
        single_udd = json.loads(args.single_udd.read_text()) if args.single_udd else bundle["udd"]
        write(f"_nchw_native_{dtype}", of(single), single_udd["id"])
        write(f"_nchw_native_split_c_{dtype}", of(split), split_udd["id"] if split_udd else None)
        for recipe, entries in sorted(recipes.items()):
            if recipe not in recipe_udds:
                parser.error(f"recipe {recipe} instances need --recipe-udd {recipe}=<udd>")
            write(f"_nchw_native_{recipe}_{dtype}", of(entries), recipe_udds[recipe]["id"])

    families = collections.Counter(
        (
            e["identity"].algorithm,
            e["identity"].dtype_a,
            e["recipe"] or ("split_c" if e["split"] else "single"),
        )
        for e in every
    )
    report = {
        "requested": len(dict.fromkeys(requested)),
        "candidates": len(wanted),
        "kept": len(kept),
        "entries": len(every),
        "single": len(single),
        "split_c": len(split),
        "recipes": {name: len(entries) for name, entries in sorted(recipes.items())},
        "families": {"/".join(k): v for k, v in sorted(families.items())},
        "dropped": dropped,
        "ordinals": sum(1 for g in tuples.values() if len(g) > 1),
    }
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
