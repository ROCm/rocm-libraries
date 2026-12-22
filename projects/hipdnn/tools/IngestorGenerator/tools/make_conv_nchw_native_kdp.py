#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCHW packs of a gfx950 or gfx942 conv AOT engine.

The engines ``hipkernel:Gfx950Conv{Fwd,Dgrad,Wgrad}Aot`` and
``hipkernel:Gfx942Conv{Fwd,Dgrad}Aot`` serve NCHW graphs by transposing their
operands around NHWC kernels. This tool adds rocKE's
native-NCHW direct kernels next to those plans, as KDPs in the engine's bundle
directory (beside ``<bundle>_nchw_transpose.kdp.json``), without touching any
existing descriptor: the engine's KMD, UED, UDDs and every existing KDP stay
byte-identical.

Input: rocKE ``KernelIdentity`` labels (one per line, ``#`` comments), for
example the winners of a profile. Each label is taken as is and with its other
16-bit dtype (``--mirror``); a label the rocKE adapter cannot package
(``nchw_native_label_reason`` in
``rocke/library/builders/common/convolution_nchw_native.py``) is dropped and
listed. Output, in ``--bundle``'s ``artifacts/`` (the bundle's DVC output: run
``dvc add artifacts`` afterwards, see descriptors/README.md):

* ``<bundle>_nchw_native[_<tag>]_<dtype>.kdp.json``: single-launch instances,
  dispatched by ``--single-udd`` (default: the engine's main UDD, as fwd and dgrad
  do; wgrad's main UDD is its NHWC handler, so wgrad passes its own);
* ``<bundle>_nchw_native[_<tag>]_split_c_<dtype>.kdp.json``: split-C forward
  instances (also the stride-1 dgrad through the forward kernel), whose
  ``sources`` are ``conv`` and ``reduce``, dispatched by ``--split-c-udd``;
* wgrad: ``<bundle>_nchw_native[_<tag>]_<pack>_<dtype>.kdp.json``, the
  multi-launch packs (``fold``, ``ts``, ``pwts``, ``pwfts``, ``stemts``;
  :data:`RECIPE_LAUNCHES`), each dispatched by ``--recipe-udd <pack>=<udd>``.

``--tag`` names a catalog of its own (for example the KCYX-filter twins), so a
second run leaves the other catalogs of the bundle in place.

Each kernel's ``instance_id`` is the label; its id is uuid5 of the label (the
namespace of ``make_conv_aot_config.py``). ``layout`` is ``NCHW`` and
``kernel_family`` 2 (native NCHW). Every other KMD field is matcher-only: its
KMD default, the identity's caps and the spec's resolved tiles where the KMD has
a field of that meaning (ranking features only; the engine reads the label).
String fields keep values the engine's trained ranker knows, so it can still
rank a catalog holding these kernels. When two instances would share every UED
knob (``enumerateCandidates`` refuses that), ``--ordinal-field`` tells them
apart: an instance listed in an ``--ordinals-from`` KDP keeps its ordinal there,
and the others take ordinals past every ordinal those KDPs and the bundle's
other native catalogs use.

    python tools/make_conv_nchw_native_kdp.py --rocke-root "$ROCKE" \\
        --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot --direction fwd \\
        --labels fwd_native_labels.txt --labels extra.txt --mirror

A wgrad run with the shipped catalogs' packs and dispatches
(``W=$DESC/rocKE/gfx950_conv_wgrad_aot``, ``U=$W/gfx950_conv_wgrad_aot_nchw``;
``--splits`` gives each label's split degrees, ``--default-splits`` the others')::

    python tools/make_conv_nchw_native_kdp.py --rocke-root "$ROCKE" \\
        --bundle "$W" --direction wgrad --labels wgrad_native_labels.txt --mirror \\
        --splits wgrad_native_labels_meta.tsv --wgrad-two-stage \\
        --ordinal-field q_tiles --single-udd "${U}_single.udd.json" \\
        --recipe-udd fold="${U}_fold.udd.json" --recipe-udd ts="${U}_ts.udd.json" \\
        --recipe-udd pwts="${U}_pw_ts.udd.json" --recipe-udd pwfts="${U}_pw_ts.udd.json" \\
        --recipe-udd stemts="${U}_stem_ts.udd.json"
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
    Path(__file__).resolve().parents[5]
    / "dnn-providers"
    / "hip-kernel-provider"
    / "rocke"
)
NATIVE_SOURCE = "builders/common/convolution_nchw_native.py"
NATIVE_BUILDER = "build_gfx950_conv_nchw_native_aot"
SPLIT_REDUCE_BUILDER = "build_gfx950_conv_nchw_native_aot_split_reduce"
#: Multi-launch recipes (``<recipe>:<label>`` instance ids): their launches in order,
#: each the builder of that launch ("" = the label's own kernel). Only the
#: backward-weight recipes are packaged.
RECIPE_LAUNCHES = {
    "pw": (("subsample", "build_gfx950_conv_nchw_native_aot_subsample2"), ("conv", "")),
}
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
        "fold": (
            ("conv", ""),
            ("fold", "build_gfx950_conv_nchw_native_aot_wgrad_fold"),
        ),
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
        "stemts": RECIPE_LAUNCHES["stem"][:2]
        + (WGRAD_CAST_LAUNCH,)
        + RECIPE_LAUNCHES["stem"][2:],
    }
)


def two_stage_twin(identity):
    """``identity`` with the ``two_stage`` knob set (its fp32-workspace binary)."""
    from dataclasses import replace as _replace

    knobs = json.loads(identity.knobs) if identity.knobs else {}
    knobs[TWO_STAGE_KNOB] = True
    return _replace(identity, knobs=json.dumps(knobs, sort_keys=True))


def is_two_stage(identity) -> bool:
    """rocKE's ``is_two_stage_wgrad`` of ``identity`` (rocKE must be bound)."""
    from builders.common import convolution_nchw_native as native

    return native.is_two_stage_wgrad(
        native.Gfx950ConvNchwNativeAotSpec(identity.label())
    )


#: The algorithm whose instances also take a launch-time split (the wgrad split
#: kernarg): one catalog entry per (instance_id, split), the split in ``split_k``.
SPLIT_ALGORITHM = "direct_nchw_wgrad"
SPLIT_FIELD = "split_k"
#: The spec fields the builder reads (Gfx950ConvNchwNativeAotSpec), bound to the KMD
#: fields of the same name; every other KMD field is matcher-only.
SPEC_FIELDS = ("instance_id", "dtype", "wave_size", "layout", "kernel_family")
KERNEL_FAMILY_NATIVE_NCHW = 2
DIRECTIONS = {"fwd": "direct_fwd", "dgrad": "direct_dgrad", "wgrad": "direct_wgrad"}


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
    return int(value)


#: The KMD fields ranking_fields() sets from an instance's caps and tiles; with FIXED,
#: the fields an --ordinal-field must not overwrite.
RANKED_FIELDS = (
    "filter_h",
    "filter_w",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "dilation_h",
    "dilation_w",
    "cpg",
    "kpg",
    "grouped",
    "tile_h",
    "tile_w",
    "tile_k_out",
    "ck",
    "waves_m",
    "waves_n",
    "split_c",
    "waves_per_eu",
)
#: A --tag: lower-case letters and digits only (it is part of a file name, and
#: "split_c" would name the untagged split-C catalog).
TAG_PATTERN = re.compile(r"[a-z0-9]+")


def check_dvc_outputs(bundle: Path) -> None:
    """Refuse a bundle whose DVC outputs (artifacts/, heuristics/) are not pulled.

    Without a ``dvc pull`` the directories are missing or partial: the collision,
    ordinal and ranker-vocabulary checks would see nothing, and a following
    ``dvc add artifacts`` would drop the committed catalogs."""
    for meta in sorted(bundle.glob("*.dvc")):
        text = meta.read_text()
        path = re.search(r"^\s*path:\s*(\S+)\s*$", text, re.M)
        nfiles = re.search(r"^\s*nfiles:\s*(\d+)\s*$", text, re.M)
        if path is None or nfiles is None:
            continue  # a single-file output
        out = bundle / path.group(1)
        found = sum(1 for f in out.rglob("*") if f.is_file()) if out.is_dir() else -1
        if found < int(nfiles.group(1)):
            raise SystemExit(
                f"{out} is not pulled ({meta.name} records {nfiles.group(1)} files, "
                f"found {max(found, 0)}): run `dvc pull -r ingestor` first"
            )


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


def target_arch(bundle: Path, requested=None, supported=None) -> str:
    """The arch the labels and KDPs of ``bundle`` are for: the ``<arch>_`` prefix
    of its name, which must be one of ``supported`` (when given: the archs
    native-NCHW instances are packaged for). ``requested`` (``--arch``) only
    asserts that arch, it never overrides it: a pack built for another arch
    would be served by this engine. The name is the bundle path's own, not a
    symlink target's: load_bundle names the bundle's files after it too."""
    arch = Path(bundle).absolute().name.split("_", 1)[0]
    if supported is not None and arch not in supported:
        raise ValueError(
            f"bundle {Path(bundle).name}: native-NCHW instances are packaged for "
            f"{', '.join(supported)}, not {arch}"
        )
    if requested is not None and requested != arch:
        raise ValueError(f"--arch {requested} does not match the bundle's {arch}")
    return arch


def load_bundle(bundle: Path) -> dict:
    name = bundle.name
    read = lambda suffix: json.loads(
        (bundle / f"{name}{suffix}").read_text()
    )  # noqa: E731
    out = {
        "name": name,
        "kmd": read(".kmd.json"),
        "ued": read(".ued.json"),
        "udd": read(".udd.json"),
    }
    umds = sorted(bundle.glob("*.umd.json"))
    out["umds"] = [json.loads(p.read_text()) for p in umds]
    vocab = {}
    for model in sorted(bundle.glob("heuristics/**/heuristic.uhd.json")):
        for key, codes in (
            json.loads(model.read_text()).get("categorical_encoding", {}).items()
        ):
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
        help="dispatch of a multi-launch recipe's pack, as RECIPE=<path to the UDD>",
    )
    parser.add_argument("--ordinal-field", default="block_q")
    parser.add_argument(
        "--tag",
        default="",
        help="catalog tag: write <bundle>_nchw_native_<tag>[_split_c]_<dtype>.kdp.json "
        "and leave the bundle's other native catalogs in place",
    )
    parser.add_argument(
        "--ordinals-from",
        action="append",
        default=[],
        type=Path,
        help="a KDP whose instances keep their --ordinal-field value (repeatable); "
        "the tool's own catalogs it rewrites always count as one, unless --renumber",
    )
    parser.add_argument(
        "--renumber",
        action="store_true",
        help="number every instance afresh instead of keeping the ordinals of the "
        "catalogs this run rewrites",
    )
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
    parser.add_argument(
        "--arch",
        default=None,
        help="assert the target arch: the arch always comes from the bundle name's "
        "<arch>_ prefix (e.g. gfx942 for gfx942_conv_fwd_aot); a different --arch "
        "fails instead of overriding it",
    )
    args = parser.parse_args(argv)

    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_nchw_native as native
    from kernels.conv.kernel_identity import KernelIdentity

    try:
        arch = target_arch(args.bundle, args.arch, native.ARCHES)
    except ValueError as error:
        parser.error(str(error))

    if args.tag and not TAG_PATTERN.fullmatch(args.tag):
        parser.error(f"--tag {args.tag!r} must be lower-case letters and digits")
    if args.tag in RECIPE_LAUNCHES:
        # <bundle>_nchw_native_<tag>_<dtype> would be the untagged recipe pack's name.
        parser.error(f"--tag {args.tag!r} is the name of a multi-launch recipe pack")
    check_dvc_outputs(args.bundle)
    bundle = load_bundle(args.bundle)
    # The catalogs are DVC content (descriptors/README.md), beside the bundle's NHWC KDPs.
    kdp_dir = args.bundle / "artifacts"
    kdp_dir.mkdir(exist_ok=True)
    kmd, ued = bundle["kmd"], bundle["ued"]
    kmd_names = {f["name"] for f in kmd["fields"]}
    kmd_types = {f["name"]: f["type"] for f in kmd["fields"]}
    if (
        args.ordinal_field not in ued["knobs"]
        or kmd_types.get(args.ordinal_field) != "int"
    ):
        parser.error(
            f"--ordinal-field {args.ordinal_field} is not an int knob of the UED"
        )
    if args.ordinal_field in RANKED_FIELDS or args.ordinal_field in FIXED:
        parser.error(
            f"--ordinal-field {args.ordinal_field} is set from the instance itself"
        )
    umd = [u for u in bundle["umds"] if u.get("scope") == "kernel"]
    if len(umd) != 1:
        parser.error("the bundle must hold exactly one kernel-scope UMD")

    requested = read_labels(args.labels)
    wanted = list(dict.fromkeys(requested))
    if args.mirror:
        mirrors = []
        for label in wanted:
            try:
                mirrors.append(native.mirror_label(label))
            except (KeyError, ValueError, TypeError):
                pass  # not a label: dropped below with its reason
        wanted = list(dict.fromkeys(wanted + mirrors))
    dropped, kept = {}, []
    for instance_id in wanted:
        recipe, label = native.split_recipe(instance_id)
        why = native.nchw_native_label_reason(instance_id, arch)
        identity = KernelIdentity.from_label(label) if why is None else None
        if why is None and identity.direction != DIRECTIONS[args.direction]:
            why = f"direction {identity.direction} is not {DIRECTIONS[args.direction]}"
        if why is None and recipe and recipe not in RECIPE_LAUNCHES:
            why = f"recipe {recipe} has no launch list here"
        if why is None:
            kept.append((instance_id, recipe, identity))
        else:
            dropped[instance_id] = why
    kept.sort(key=lambda entry: entry[0])
    if not kept:
        for instance_id, why in dropped.items():
            print(f"dropped {instance_id}: {why}", file=sys.stderr)
        parser.error("no requested label is a packageable native instance")
    recipe_udds = {}
    for item in args.recipe_udd:
        name, _, path = item.partition("=")
        recipe_udds[name] = json.loads(Path(path).read_text())

    def packs_of(recipe, identity):
        """The multi-launch packs an instance can land in: its recipe, "fold" for a
        depthwise / patch wgrad pass, and "<recipe>ts" for a two-stage dense wgrad
        (every --wgrad-two-stage entry of split > 1 may become one)."""
        base = recipe
        if not base and identity.algorithm in native.WGRAD_FOLDED:
            base = "fold"
        if is_two_stage(identity):
            return {f"{base}ts"}
        packs = {base} if base else set()
        if args.wgrad_two_stage and identity.algorithm == SPLIT_ALGORITHM:
            packs.add(f"{base}ts")
        return packs

    # Checked before any catalog is rewritten.
    for recipe in sorted(set().union(*(packs_of(r, i) for _, r, i in kept))):
        if recipe not in recipe_udds:
            parser.error(f"recipe {recipe} instances need --recipe-udd {recipe}=<udd>")

    single, split = [], []
    recipes = collections.defaultdict(list)
    tuples = collections.defaultdict(list)
    split_table = read_splits(args.splits) if args.splits else {}
    default_splits = [int(x) for x in args.default_splits.split(",") if x]

    def splits_of(instance_id, recipe, identity):
        """The split degrees of a split instance ([None] for any other); [1] for a
        non-atomic one, whose plain-store epilogue takes no split (the engine refuses
        every other degree)."""
        if identity.algorithm != SPLIT_ALGORITHM:
            return [None]
        if not getattr(native.probe_spec(instance_id), "atomic", True):
            return [1]
        label = identity.label()
        seen = (
            split_table.get(label)
            or split_table.get(native.split_recipe(native.mirror_label(label))[1])
            or default_splits
        )
        if recipe == "stem":
            # rocKE's stem split cap: the phase binaries' 16-bit atomics past this
            # many partials leave the verify tolerance.
            from kernels.common.conv_direct_nchw_stem_wgrad import STEM_MAX_SPLIT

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
                why = native.nchw_native_label_reason(twin_id)
                if why is not None:
                    raise SystemExit(f"{instance_id}: its two-stage twin {why}")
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
        if not recipe and identity.algorithm in native.WGRAD_FOLDED:
            recipe = "fold"
        if is_two_stage(identity):
            # The fp32-workspace form: its own pack (the recipe's launches + cast).
            metadata[TWO_STAGE_KNOB] = 1
            recipe = f"{recipe}ts"
        metadata = complete({k: v for k, v in metadata.items() if k in kmd_names}, kmd)
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(
                    f"{label}: {name}={value!r} is unknown to the engine's ranker"
                )
        # The engines' label parser reads split_c from the label's knobs; the routing
        # here reads the resolved spec: they must agree.
        label_split = int(
            (json.loads(identity.knobs) if identity.knobs else {}).get("split_c", 1)
        )
        if label_split != getattr(spec, "split_c", 1):
            raise SystemExit(
                f"{instance_id}: split_c {label_split} in the label, "
                f"{getattr(spec, 'split_c', 1)} in its spec"
            )
        is_split = getattr(spec, "split_c", 1) > 1 and identity.algorithm in (
            "direct_nchw_fwd",
            "direct_nchw_dgrad_fprop",
        )
        entry = {
            "identity": identity,
            "metadata": metadata,
            "split": is_split,
            "recipe": recipe,
            "key": (
                instance_id
                if split_degree is None
                else f"{instance_id}@split={split_degree}"
            ),
        }
        if recipe:
            if is_split:
                raise SystemExit(f"{instance_id}: a recipe instance cannot be split-C")
            recipes[recipe].append(entry)
        else:
            (split if is_split else single).append(entry)
        tuples[(metadata["dtype"],) + tuple(metadata[k] for k in ued["knobs"])].append(
            entry
        )
    # Ordinals: an instance of an --ordinals-from KDP, or of one of the catalogs this
    # run rewrites (unless --renumber), keeps its own; every other instance of a
    # colliding knob tuple takes the next ordinal past every one in use (those KDPs and
    # every other KDP of the bundle).
    kept_ordinals, used = {}, collections.defaultdict(set)
    # The catalogs this run writes: the single-launch and split-C packs and every
    # multi-launch recipe pack of the tag, written or not (a pack this run leaves empty
    # is deleted, so a recipe dropped from the labels does not leave a stale pack).
    tag = f"_{args.tag}" if args.tag else ""
    own = {
        f"{bundle['name']}_nchw_native{tag}{suffix}_{dt}.kdp.json"
        for dt in ("fp16", "bf16")
        for suffix in ("", "_split_c", *(f"_{r}" for r in RECIPE_LAUNCHES))
    }
    own_existing = (
        []
        if args.renumber
        else [kdp_dir / n for n in sorted(own) if (kdp_dir / n).exists()]
    )
    keep_from = list(args.ordinals_from) + own_existing
    # Every other KDP of the bundle is dispatched in the same engine: its knob tuples
    # and instance ids are taken too. That is every KDP of artifacts/ (the NHWC
    # catalogs, the other native catalogs) and of the bundle directory (the NCHW
    # transpose / prep / tail packs).
    others = [
        p
        for p in sorted(kdp_dir.glob("*.kdp.json"))
        + sorted(args.bundle.glob("*.kdp.json"))
        if p.name not in own
    ]
    other_tuples = collections.defaultdict(list)
    other_ids = collections.defaultdict(list)
    for path in keep_from + others:
        for desc in json.loads(Path(path).read_text())["kernelDescriptors"]:
            md = complete(desc["metadata"], kmd)
            if path in others:
                other_tuples[
                    (md.get("dtype"),) + tuple(md.get(k) for k in ued["knobs"])
                ].append(Path(path).name)
                other_ids[md.get("instance_id")].append(Path(path).name)
            key = (md.get("dtype"),) + tuple(
                md.get(k) for k in ued["knobs"] if k != args.ordinal_field
            )
            used[key].add(md.get(args.ordinal_field, 0))
            if path in keep_from:
                kept_ordinals.setdefault(
                    md["instance_id"], md.get(args.ordinal_field, 0)
                )
    for group in tuples.values():
        key = (group[0]["metadata"]["dtype"],) + tuple(
            group[0]["metadata"][k] for k in ued["knobs"] if k != args.ordinal_field
        )
        for entry in group:
            ordinal = kept_ordinals.get(entry["metadata"]["instance_id"])
            if ordinal is not None:
                entry["metadata"][args.ordinal_field] = ordinal
                used[key].add(ordinal)
        fresh = [e for e in group if e["metadata"]["instance_id"] not in kept_ordinals]
        if len(fresh) == 1 and len(group) == 1 and not used[key]:
            continue  # alone in the engine: the KMD default stays
        for entry in fresh:
            ordinal = max(used[key] | {0}) + 1
            entry["metadata"][args.ordinal_field] = ordinal
            used[key].add(ordinal)
    every = single + split + [e for group in recipes.values() for e in group]
    # The engine's candidates share the graph's dtype: a tuple collides within one dtype.
    final = collections.Counter(
        (e["metadata"]["dtype"],) + tuple(e["metadata"][k] for k in ued["knobs"])
        for e in every
    )
    collided = sorted(
        e["key"]
        for e in every
        if final[
            (e["metadata"]["dtype"],) + tuple(e["metadata"][k] for k in ued["knobs"])
        ]
        > 1
    )
    if collided:
        raise SystemExit(
            "knob tuples still collide after the ordinal: " + ", ".join(collided)
        )
    duplicates = sorted(
        f"{e['metadata']['instance_id']}: "
        + ", ".join(sorted(set(other_ids[e["metadata"]["instance_id"]])))
        for e in every
        if e["metadata"]["instance_id"] in other_ids
    )
    if duplicates:
        raise SystemExit(
            "instances already in other KDPs of the bundle: " + "; ".join(duplicates)
        )
    clashes = sorted(
        f"{key}: {', '.join(sorted(set(other_tuples[key])))}"
        for key in final
        if key in other_tuples
    )
    if clashes:
        raise SystemExit(
            "knob tuples collide with other KDPs of the bundle: " + "; ".join(clashes)
        )

    engine_id = ued["id"]
    split_udd = None
    if split:
        if args.split_c_udd is None:
            parser.error("split-C instances need --split-c-udd")
        split_udd = json.loads(args.split_c_udd.read_text())
    # Read before any catalog is rewritten.
    single_udd = (
        json.loads(args.single_udd.read_text()) if args.single_udd else bundle["udd"]
    )

    def source(builder, spec_dict):
        return {
            "kind": "rocke",
            "source": NATIVE_SOURCE,
            "builder": builder,
            "spec": spec_dict,
        }

    def descriptor(entry):
        md = entry["metadata"]
        label = entry["key"]  # the instance_id, and the split of a split instance
        spec_dict = {name: md[name] for name in SPEC_FIELDS}
        # A name digest, not a security hash.
        digest = hashlib.sha1(label.encode(), usedforsecurity=False).hexdigest()[:20]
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
        path = kdp_dir / f"{bundle['name']}{suffix}.kdp.json"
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
            "arch": [arch],
        }
        with open(path, "w", newline="\n") as stream:
            json.dump(kdp, stream, indent=2)
            stream.write("\n")
        return path

    for path in own:
        if (kdp_dir / path).exists():
            (kdp_dir / path).unlink()
    # One pack per dtype and launch count keeps each file well below 1 MB.
    for dtype in ("fp16", "bf16"):
        of = lambda entries: [
            e for e in entries if e["metadata"]["dtype"] == dtype
        ]  # noqa: E731
        write(f"_nchw_native{tag}_{dtype}", of(single), single_udd["id"])
        write(
            f"_nchw_native{tag}_split_c_{dtype}",
            of(split),
            split_udd["id"] if split_udd else None,
        )
        for recipe, entries in sorted(recipes.items()):
            write(
                f"_nchw_native{tag}_{recipe}_{dtype}",
                of(entries),
                recipe_udds[recipe]["id"],
            )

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
        # Entries told apart from another instance by a non-default ordinal.
        "ordinals": sum(1 for e in every if e["metadata"].get(args.ordinal_field)),
    }
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
