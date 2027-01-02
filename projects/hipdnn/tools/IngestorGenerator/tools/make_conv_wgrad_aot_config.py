#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Turn rocKE AOT backward-weight conv instances into a wgrad AOT engine config.

gfx950 only (the adapter's own scope --
``builders.common.convolution_backward_filter``, unlike dgrad's multi-arch
``TARGETS``/``SPEC_CLASSES`` indirection). The input is JSON lists of rocKE
``KernelIdentity`` dicts (or objects carrying one under ``"identity"``); the
output is a packaged-dialect generator config, followed by a
``--stabilize-ids`` step. The YAML dumper, variant layout and id derivation are
the conv AOT tools' shared ones (``conv_aot_common.py``), with the engine as
its own product engine: kernel ids are ``uuid5(INSTANCE_UUID_NAMESPACE,
instance_id)`` and the bundle names its own native symbols (no
``native_symbols_from``).

Every entry must be a wgrad identity of gfx950 in fp16 or bf16 that the
packaged launch runs: an implicit-GEMM identity of the wgrad AOT sweep
(``benchmarks/common/kernel_sweep.py``), including a ``two_stage`` one -- the
Stage 2 fold (``direct_wgrad_reduce``) is packaged alongside it, not refused --
or a wgrad identity of the direct sweep
(``benchmarks/common/direct_kernel_sweep.py``) of a packaged algorithm
(:func:`packaged_direct_algorithms`), including the fold helper
(``direct_wgrad_fold``) five of its seven direct families need. The helpers are
packaged as kernels of their own family (``kernel_family`` 2) that the kernel
matcher never admits; the dispatch handler loads them from the same pack.
Anything else is listed with its reason and the tool exits non-zero, unless
``--skip-unsupported`` is given.

An engine's shipped catalog is ``configs/gfx950_conv_wgrad_aot_<dtype>.instances.json``,
written by ``tools/enumerate_conv_wgrad_aot_instances.py``::

    python tools/make_conv_wgrad_aot_config.py --rocke-root "$ROCKE" \\
        --instances configs/gfx950_conv_wgrad_aot_{fp16,bf16}.instances.json \\
        --output "$WORK"/wgrad_aot.yaml
    python generate.py --config "$WORK"/wgrad_aot.yaml --output-dir "$GENERATED" --force
    python tools/make_conv_wgrad_aot_config.py --stabilize-ids "$GENERATED"/<...>/*.kdp.json

The stabilized KDPs go into the bundle's DVC output ``artifacts/`` (not beside its
small descriptors); run ``dvc add artifacts`` in the bundle and push it (see
``descriptors/README.md``).

The catalog is split into packs (:data:`SHARDINGS`): by default one per dtype and
implicit-GEMM pipeline, plus one per dtype for the direct and helper kernels.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402
import launch_surface  # noqa: E402

ARCH = "gfx950"
PRODUCT_ENGINE = "hipkernel:Gfx950ConvWgradAot"
#: The rocKE adapter every kernel of every wgrad bundle is built by.
ADAPTER_SOURCE = "builders/common/convolution_backward_filter.py"
#: The in-repo rocKE tree, the default ``--rocke-root``.
DEFAULT_ROCKE_ROOT = (
    launch_surface.find_repo_root(_HERE) / "dnn-providers/hip-kernel-provider/rocke"
)

_bind_rocke = _common.bind_rocke
engine_slug = _common.engine_slug
dump_config = _common.dump_config
INSTANCE_UUID_NAMESPACE = _common.INSTANCE_UUID_NAMESPACE


def _spec_cls():
    """``Gfx950ConvWgradAotSpec``, read once rocKE is bound."""
    from builders.common.convolution_backward_filter import Gfx950ConvWgradAotSpec

    return Gfx950ConvWgradAotSpec


def _adapter():
    import builders.common.convolution_backward_filter as adapter

    return adapter


def kernel_uuid(instance_id: str, engine_name: str | None = None) -> str:
    """:func:`conv_aot_common.kernel_uuid` with this engine as the product
    (and, by default, as ``engine_name``)."""
    return _common.kernel_uuid(
        instance_id, engine_name or PRODUCT_ENGINE, PRODUCT_ENGINE
    )


def stabilize_ids(kdp_path: Path, engine_name: str | None = None) -> int:
    """:func:`conv_aot_common.stabilize_ids` with this engine as the product
    (and, by default, as ``engine_name``)."""
    return _common.stabilize_ids(
        kdp_path, engine_name or PRODUCT_ENGINE, PRODUCT_ENGINE
    )


# ---------------------------------------------------------------------------
# Field layout -- derived from the spec dataclass itself (never hand-copied,
# so it cannot drift from the adapter it packages).
# ---------------------------------------------------------------------------


def _field_names() -> list[str]:
    import dataclasses

    return [f.name for f in dataclasses.fields(_spec_cls())]


def spec_order() -> tuple:
    """The implicit-GEMM descriptor's required fields, in declaration order:
    everything up to and including ``two_stage`` (the direct/helper-only
    fields -- ``kernel_family`` on -- start right after it)."""
    names = _field_names()
    return tuple(names[: names.index("kernel_family")])


#: The fields every direct and helper instance states after SPEC_ORDER, with
#: their KMD builder_default (an implicit-GEMM descriptor omits them).
DIRECT_FIELDS = {
    "kernel_family": 0,
    "direct_variant": "none",
    "filter_h": 0,
    "filter_w": 0,
    "stride_h": 0,
    "stride_w": 0,
    "pad_h": 0,
    "pad_w": 0,
    "dilation_h": 0,
    "dilation_w": 0,
    "cpg": 0,
    "kpg": 0,
}
DIRECT_SPEC_ORDER_SUFFIX = tuple(DIRECT_FIELDS)


def direct_spec_order() -> tuple:
    return spec_order() + DIRECT_SPEC_ORDER_SUFFIX


def _knob_fields() -> dict:
    """Every per-variant knob field (after DIRECT_FIELDS), each defaulting to
    0: the adapter's own ``_KNOB_DEFAULTS``, not a second list that could
    drift from it."""
    return dict(_adapter()._KNOB_DEFAULTS)


def _direct_variant_fields() -> dict:
    """Per direct/helper variant, the knob fields it states, in KMD order
    (the adapter's own ``AOT_WGRAD_DIRECT_KNOBS``)."""
    order = list(_knob_fields())
    adapter = _adapter()
    out = {}
    for variant, mapping in adapter.AOT_WGRAD_DIRECT_KNOBS.items():
        fields = set(mapping.values())
        out[variant] = tuple(f for f in order if f in fields)
    return out


_STRING_FIELDS = (
    "dtype",
    "pipeline",
    "epilogue",
    "instance_id",
    "layout",
    "lds_layout",
    "direct_variant",
)


def _int_fields() -> tuple:
    return tuple(
        f
        for f in direct_spec_order() + tuple(_knob_fields())
        if f not in _STRING_FIELDS
    )


#: The UED knobs: every KMD field that tunes a kernel, so the ranking model can
#: tell apart the instances one problem admits. Left out: the fields that only
#: restate the problem the instance was matched to (dtype, layout, the direct
#: filter/stride/pad/dilation/cpg/kpg), the constants (wave_size) and
#: instance_id.
def engine_knobs() -> tuple:
    fixed = (
        "kernel_family",
        "direct_variant",
        "tile_m",
        "tile_n",
        "tile_k",
        "warp_m",
        "warp_n",
        "warp_tile_m",
        "warp_tile_n",
        "warp_tile_k",
        "pipeline",
        "epilogue",
        "vector_size_a",
        "vector_size_b",
        "vector_size_c",
        "lds_k_outer",
        "grouped",
        "async_dma",
        "unroll_k",
        "lds_k_pad",
        "lds_layout",
        "group_merge",
        "ws_replicas",
        "prefetch_addr",
        "prefetch_global_regs",
        "split_k",
        "two_stage",
    )
    return fixed + tuple(_knob_fields()) + (ATOMIC_16BIT_FIELD,)


#: The engine's 16-bit atomic split-K opt-out, as a UED knob: 1 on exactly the
#: instances that reduce through the packed 16-bit atomic into dW (a
#: single-stage implicit-GEMM instance with a split-K epilogue), 0 on every
#: other. An engine config pinning ``atomic_16bit_split_k=0`` drops those
#: instances through the SDK's knob filter, and the rest are ranked as before
#: (the two-stage instances still split, through their fp32 workspace). The
#: rocKE dispatcher states the same setting as
#: ``ConvGroupedRequest.allow_16bit_atomic_split_k``. Matcher-only: no builder
#: reads it, so it is stated per shape as ``resolved`` metadata and changes no
#: binary.
ATOMIC_16BIT_FIELD = "atomic_16bit_split_k"


def atomic_16bit_split_k(spec) -> int:
    """:data:`ATOMIC_16BIT_FIELD`'s value for ``spec``: rocKE's own
    ``wgrad_uses_packed_16bit_atomic`` predicate (the one the dispatcher and the
    adapter read), not a restatement of it."""
    from types import SimpleNamespace

    from kernels.common.conv_split_k import wgrad_uses_packed_16bit_atomic

    if spec.is_direct:
        return 0
    identity = SimpleNamespace(
        split_k=spec.split_k, two_stage=bool(spec.two_stage), dtype_d=spec.dtype
    )
    return int(wgrad_uses_packed_16bit_atomic(identity))


IMPLICIT_VARIANT_NAME = "gfx950_conv_wgrad_aot_{dtype}_{instance_id}"
_DIRECT_VARIANT_NAMES = {
    "direct_wgrad": "gfx950_conv_wgrad_aot_direct_{dtype}_{instance_id}",
    "direct_wgrad_tiled": "gfx950_conv_wgrad_aot_tiled_{dtype}_{instance_id}",
    "direct_wgrad_dw": "gfx950_conv_wgrad_aot_dw_{dtype}_{instance_id}",
    "direct_wgrad_dw_cols": "gfx950_conv_wgrad_aot_dw_cols_{dtype}_{instance_id}",
    "direct_wgrad_dw_mfma": "gfx950_conv_wgrad_aot_dw_mfma_{dtype}_{instance_id}",
    "direct_wgrad_gather": "gfx950_conv_wgrad_aot_gather_{dtype}_{instance_id}",
    "direct_wgrad_grouped_mfma": "gfx950_conv_wgrad_aot_grouped_mfma_{dtype}_{instance_id}",
    "direct_wgrad_fold": "gfx950_conv_wgrad_aot_fold_{dtype}_{instance_id}",
    "direct_wgrad_reduce": "gfx950_conv_wgrad_aot_reduce_{dtype}_{instance_id}",
}


def kmd_fields() -> list:
    """The KMD: SPEC_ORDER required, then the direct fields and knobs with
    defaults."""
    int_fields = _int_fields()
    return (
        [
            {"name": name, "type": "int" if name in int_fields else "string"}
            for name in spec_order()
        ]
        + [
            {
                "name": name,
                "type": "int" if name in int_fields else "string",
                "default_value": default,
                "builder_default": True,
            }
            for name, default in {**DIRECT_FIELDS, **_knob_fields()}.items()
        ]
        + [{"name": ATOMIC_16BIT_FIELD, "type": "int", "default_value": 0}]
    )


# ---------------------------------------------------------------------------
# Identity -> spec
# ---------------------------------------------------------------------------


def instance_spec(identity_dict: dict):
    """``(spec, "")`` for a supported identity -- an instance of
    ``Gfx950ConvWgradAotSpec`` -- else ``(None, reason)``."""
    from benchmarks.common.kernel_cache import KernelIdentity

    identity = KernelIdentity.from_dict(identity_dict)
    if identity.arch != ARCH:
        return (
            None,
            f"no packaged wgrad engine for arch {identity.arch!r} ({ARCH} only)",
        )
    if identity.is_direct:
        return _direct_instance_spec(identity)
    return _implicit_instance_spec(identity)


def instance_specs(identities: list, jobs: int = 1) -> list:
    """:func:`instance_spec` of each identity, in order, over ``jobs`` forked
    workers."""
    return _common.map_identities(instance_spec, identities, jobs)


def _checked(spec):
    adapter = _adapter()
    ok, reason = adapter.supports_gfx950_conv_wgrad_aot(spec)
    return (spec, "") if ok else (None, reason)


_IMPLICIT_CARRIED = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
    "pipeline",
    "epilogue",
    "vector_size_a",
    "vector_size_b",
    "vector_size_c",
    "group_merge",
    "ws_replicas",
    "split_k",
    "lds_k_pad",
    "lds_layout",
)
_IMPLICIT_FLAGS = (
    "lds_k_outer",
    "grouped",
    "prefetch_addr",
    "prefetch_global_regs",
    "two_stage",
    "async_dma",
    "unroll_k",
)


#: Why a single-stage split-K implicit-GEMM identity is not packaged: it reduces its
#: partial sums through the packed 16-bit atomic (fp16 / bf16 dW), which rounds every
#: partial and is nondeterministic. Only the two-stage form (fp32 workspace) is shipped.
SINGLE_STAGE_SPLIT_K_REASON = (
    "single-stage split-K (16-bit atomic reduction) is not packaged; use two_stage"
)


def _implicit_instance_spec(identity):
    if (identity.direction, identity.algorithm) != ("wgrad", "implicit_gemm"):
        return None, (
            f"not a wgrad implicit-GEMM identity "
            f"({identity.arch}, {identity.direction}, {identity.algorithm})"
        )
    if not identity.dtype_a == identity.dtype_b == identity.dtype_d:
        return None, "mixed operand dtypes are not packaged"
    if identity.dtype_a not in _common.DTYPES:
        return None, "the packaged wgrad contract supports fp16 or bf16 only"
    if identity.split_k > 1 and not identity.two_stage:
        return None, SINGLE_STAGE_SPLIT_K_REASON
    values = {name: getattr(identity, name) for name in _IMPLICIT_CARRIED}
    values.update({name: int(getattr(identity, name)) for name in _IMPLICIT_FLAGS})
    spec = _spec_cls()(
        dtype=identity.dtype_a,
        wave_size=identity.wave_size,
        instance_id=identity.stable_hash(),
        **values,
    )
    return _checked(spec)


def _direct_instance_spec(identity):
    """A wgrad direct or helper identity: the direct sweep must be able to
    build it, and the packaged launch must run (or load) its algorithm."""
    from benchmarks.common.direct_kernel_sweep import direct_job_for_identity

    adapter = _adapter()
    if identity.algorithm not in adapter.AOT_WGRAD_DIRECT_ALGORITHMS:
        return None, (
            f"direct algorithm {identity.algorithm!r} has no packaged wgrad launch "
            f"(supported: {sorted(adapter.AOT_WGRAD_DIRECT_ALGORITHMS)})"
        )
    if not identity.dtype_a == identity.dtype_b == identity.dtype_d:
        return None, "mixed operand dtypes are not packaged"
    try:
        direct_job_for_identity(identity)
        fields = adapter.aot_wgrad_direct_instance_fields(identity)
    except (LookupError, TypeError, ValueError) as exc:
        return None, str(exc)
    spec = _spec_cls()(
        dtype=identity.dtype_a,
        tile_m=0,
        tile_n=0,
        tile_k=0,
        warp_m=0,
        warp_n=0,
        warp_tile_m=0,
        warp_tile_n=0,
        warp_tile_k=0,
        wave_size=identity.wave_size,
        pipeline="direct",
        epilogue="direct",
        vector_size_a=0,
        vector_size_b=0,
        vector_size_c=0,
        lds_k_outer=0,
        grouped=0,
        # The dataclass default (-1) is the implicit-GEMM "auto, unresolved"
        # sentinel; a direct instance's placeholder is 1 ("no split" -- see
        # _DIRECT_PLACEHOLDERS), the only value a descriptor may ship for a
        # field a binary did not leave undecided.
        split_k=1,
        instance_id=identity.stable_hash(),
        **fields,
    )
    return _checked(spec)


# ---------------------------------------------------------------------------
# Held-back families
# ---------------------------------------------------------------------------


def unranked_direct_variants() -> frozenset:
    """Direct families rocKE's catalog enumerates (the instance lists keep
    them) that the engine does not ship yet: the adapter's
    ``PROVIDER_HELD_DIRECT_VARIANTS``, one set the rocKE dispatcher's
    divergence test reads too. The installed ``sort_kernel_catalog`` ranker's
    training catalog listed them, but no training shape admitted them, so its
    categorical vocabulary has no code for their ``direct_variant``: one
    admitted kernel without a code makes the heuristic's feature extraction
    fail, and the whole ranking of every problem it serves falls back to the
    native order. Shipping one again takes a ranker trained on a corpus with
    a shape it serves, not just a retrain; :func:`uncoded_categoricals` is the
    (test-time) check that fails first."""
    return _adapter().PROVIDER_HELD_DIRECT_VARIANTS


def _is_helper(spec) -> bool:
    return spec.kernel_family == _adapter().KERNEL_FAMILY_WGRAD_HELPER


def shipped_specs(specs: list, identity_of: dict) -> tuple:
    """``(shipped, held)``: ``specs`` without the instances of the
    :func:`unranked_direct_variants` and the helpers only those launch.
    ``identity_of`` maps each spec's ``instance_id`` to its KernelIdentity
    dict."""
    import enumerate_conv_wgrad_aot_instances as enumerate_tool
    from benchmarks.common.kernel_cache import KernelIdentity

    def helpers_of(launchers):
        return {
            KernelIdentity.from_dict(helper).stable_hash()
            for s in launchers
            for helper in enumerate_tool.helper_identities(identity_of[s.instance_id])
        }

    launchers = [s for s in specs if not _is_helper(s)]
    unranked = unranked_direct_variants()
    held = {
        s.instance_id for s in launchers if s.is_direct and s.direct_variant in unranked
    }
    orphaned = helpers_of(s for s in launchers if s.instance_id in held) - helpers_of(
        s for s in launchers if s.instance_id not in held
    )
    shipped, dropped = [], []
    for s in specs:
        keep = s.instance_id not in held and s.instance_id not in orphaned
        (shipped if keep else dropped).append(s)
    return shipped, dropped


def uncoded_categoricals(kernels, uhd: dict, kmd_defaults: dict) -> list:
    """``(kernel name, feature, value)`` for every categorical ``$kernel.*``
    feature value of a kernel the matcher can admit (helpers never are) that
    ``uhd``'s ``categorical_encoding`` has no code for. ``kernels`` are KDP
    kernel descriptors; an absent field reads as its KMD default."""
    missing = []
    for kernel in kernels:
        metadata = dict(kmd_defaults, **kernel["metadata"])
        if metadata.get("kernel_family") == _adapter().KERNEL_FAMILY_WGRAD_HELPER:
            continue
        for reference, codes in uhd.get("categorical_encoding", {}).items():
            if not reference.startswith("$kernel."):
                continue
            value = metadata.get(reference[len("$kernel.") :])
            if value not in codes:
                missing.append((kernel["name"], reference, value))
    return missing


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

#: How :func:`build_config` splits a catalog into packs, one KDP each.
SHARDINGS = ("dtype", "pipeline")

#: Packs the gfx950 bundle ships beside the ones this tool writes from the catalog:
#: the bf16/fp16 ws-store two-stage twins (``*_implicit_wsst``), the extra direct
#: (``*_fx_*``) and implicit-GEMM (``*_ig_*``) kernels, and the label-carried direct
#: kernels of ``make_conv_wgrad_label_kdp.py`` (``*_c2b_*``), and the native NCHW
#: packs of ``make_conv_nchw_native_kdp.py`` (``*_nchw_native[_<recipe>]_*``). They are
#: not in the instance lists, so the catalog round trip, the catalog count and the test
#: vectors leave them out; :func:`is_supplementary_pack` names them.
SUPPLEMENTARY_PACK_PATTERN = re.compile(
    r"_(?:(?:fp16|bf16)_implicit_wsst|(?:fx|ig|c2b)_(?:fp16|bf16)"
    r"|nchw_native(?:_[a-z]+)?_(?:fp16|bf16))\.kdp\.json$"
)


def is_supplementary_pack(name: str) -> bool:
    """Whether a bundle KDP file name is one of :data:`SUPPLEMENTARY_PACK_PATTERN`."""
    return SUPPLEMENTARY_PACK_PATTERN.search(name) is not None


def shard_name(spec, sharding: str = "pipeline") -> str:
    if sharding == "dtype":
        return spec.dtype
    if sharding != "pipeline":
        raise ValueError(f"unknown sharding {sharding!r}; expected one of {SHARDINGS}")
    # The reduce helper is Stage 2 of a two-stage *implicit-GEMM* instance (see the
    # module docstring: "packaged alongside it, not refused") -- its only possible callers
    # live in the implicit shard. ConvWgradAotNative.cpp's HelperRegistry keys a helper by
    # (archive, packId, dtype, variant, extra), where packId is the pack the helper and its
    # caller were BOTH loaded from; sharding reduce into "_direct" instead leaves every
    # two-stage instance's findHelper() lookup unable to find it (a different pack), so
    # every two-stage candidate is rejected by the kernel matcher. The fold helper has no
    # such mismatch: its only callers (the folded direct families) already share "_direct".
    # The one-replica reduce is the cast of an fp32-dW direct_wgrad_tiled instance, so it
    # lives in "_direct" with its callers; build_config refuses a catalog with a two-stage
    # instance at one replica (its reduce helper would land in the other pack).
    if spec.is_direct and spec.direct_variant == "direct_wgrad_reduce":
        if spec.reduce_ws_replicas == _adapter().TILED_CAST_WS_REPLICAS:
            return f"{spec.dtype}_direct"
        return f"{spec.dtype}_implicit"
    if spec.is_direct:
        return f"{spec.dtype}_direct"
    return f"{spec.dtype}_implicit"


def _variant(name: str, order: tuple, specs: list) -> dict:
    """:func:`conv_aot_common.variant`, plus :data:`ATOMIC_16BIT_FIELD` as
    matcher-only metadata each shape states as ``resolved``."""
    out = _common.variant(name, order, specs)
    out["metadata"].append(ATOMIC_16BIT_FIELD)
    for shape, spec in zip(out["shapes"], specs):
        shape["resolved"] = {ATOMIC_16BIT_FIELD: atomic_16bit_split_k(spec)}
    return out


def _refuse_split_helper_packs(specs: list) -> None:
    """Raise ``ValueError`` when a two-stage implicit-GEMM instance runs at
    the tiled cast's replica count: :func:`shard_name` puts that reduce
    helper in the ``_direct`` pack, away from its implicit caller, and the
    C++ HelperRegistry (keyed by the pack both were loaded from) would drop
    the instance without a word."""
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    cast = _adapter().TILED_CAST_WS_REPLICAS
    split = sorted(
        s.instance_id
        for s in specs
        if not s.is_direct and s.two_stage and wgrad_ws_replicas(s.ws_replicas) == cast
    )
    if split:
        raise ValueError(
            f"two-stage instance(s) {split} run at {cast} workspace replica(s), "
            "whose reduce helper the pipeline sharding packs with the direct "
            "kernels: pick another replica count or shard by dtype"
        )


def build_config(
    specs: list,
    engine_name: str | None = None,
    authored_subpath: str = "",
    sharding: str = "pipeline",
) -> dict:
    """The generator config for ``specs`` (already validated, de-duplicated,
    all gfx950)."""
    engine_name = engine_name or PRODUCT_ENGINE
    metadata = list(direct_spec_order() + tuple(_knob_fields()))
    direct_variant_fields = _direct_variant_fields()
    if sharding == "pipeline":
        _refuse_split_helper_packs(specs)
    shards = collections.defaultdict(list)
    for spec in specs:
        shards[shard_name(spec, sharding)].append(spec)
    packs = []
    for shard in sorted(shards):
        variants = []
        implicit = [s for s in shards[shard] if not s.is_direct]
        if implicit:
            variants.append(_variant(IMPLICIT_VARIANT_NAME, spec_order(), implicit))
        for variant_name in _DIRECT_VARIANT_NAMES:
            members = [
                s
                for s in shards[shard]
                if s.is_direct and s.direct_variant == variant_name
            ]
            if members:
                order = direct_spec_order() + direct_variant_fields.get(
                    variant_name, ()
                )
                variants.append(
                    _variant(_DIRECT_VARIANT_NAMES[variant_name], order, members)
                )
        packs.append(
            {
                "name": shard,
                "arch": [ARCH],
                "kernel_defaults": {
                    "kind": "rocke",
                    "source": ADAPTER_SOURCE,
                    "builder": "build_gfx950_conv_wgrad_aot",
                },
                "variants": variants,
            }
        )
    engine = {
        "name": engine_name,
        # 1.3.0: the graph matcher gates tensor alignment (multiples of 16
        # bytes) and declines ragged tensors, so graphs declaring either reach
        # it.
        "sdk_version": "1.3.0",
        "knobs": list(engine_knobs()),
        "heuristic": "native",
    }
    return {
        "dialect": "packaged",
        "authored_subpath": authored_subpath or f"rocKE/{engine_slug(engine_name)}",
        "engine": engine,
        "kmd_fields": kmd_fields(),
        "kernel_source_kind": "rocke",
        # The two-stage workspace and a folded direct instance's partial-slot
        # scratch are sized per problem by the native handler's
        # workspaceBytes.
        "workspace_policy": "derived",
        "graph_match": {"shape": "shared_shape", "discriminator": "none"},
        "specialization": {
            "metadata_fields": metadata,
            "matcher_only_fields": [ATOMIC_16BIT_FIELD],
            "bindings": {name: {"field": name} for name in metadata},
        },
        "packs": packs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rocke-root",
        type=Path,
        default=DEFAULT_ROCKE_ROOT,
        help="rocKE tree (platform/, library/; default: the in-repo tree).",
    )
    parser.add_argument(
        "--instances",
        type=Path,
        nargs="+",
        help="JSON lists of KernelIdentity dicts, read as one catalog.",
    )
    parser.add_argument("--output", type=Path, help="Generator config to write.")
    parser.add_argument(
        "--skip-unsupported",
        action="store_true",
        help="Drop unsupported identities (each is still reported) instead of failing.",
    )
    parser.add_argument(
        "--engine-name",
        default=None,
        help="Engine the bundle declares, and whose kernel ids --stabilize-ids "
        f"derives (default: {PRODUCT_ENGINE}).",
    )
    parser.add_argument(
        "--authored-subpath",
        default="",
        help="The bundle's authored subpath (default: rocKE/<engine slug>).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(32, os.cpu_count() or 1),
        help="Worker processes that convert the identities (default: %(default)s).",
    )
    parser.add_argument(
        "--sharding",
        choices=SHARDINGS,
        default="pipeline",
        help="How the catalog is split into packs, one KDP each (default: %(default)s).",
    )
    parser.add_argument(
        "--stabilize-ids",
        type=Path,
        nargs="+",
        metavar="KDP",
        help="Rewrite each generated .kdp.json's kernel UUIDs from instance_id, then exit.",
    )
    args = parser.parse_args(argv)
    _bind_rocke(args.rocke_root)
    args.engine_name = args.engine_name or PRODUCT_ENGINE

    if args.stabilize_ids:
        for kdp in args.stabilize_ids:
            count = stabilize_ids(kdp, args.engine_name)
            print(f"{kdp}: stabilized {count} kernel id(s)")
        return 0
    if not (args.instances and args.output):
        parser.error("--instances and --output are required")

    entries = []
    for path in args.instances:
        listed = json.loads(path.read_text())
        if not isinstance(listed, list):
            parser.error(f"--instances {path} must hold a JSON list")
        entries += listed
    specs, seen, rejected = [], set(), []
    identities = {}
    for index, entry in enumerate(entries):
        identity = entry.get("identity", entry) if isinstance(entry, dict) else None
        if isinstance(identity, dict):
            identities[index] = identity
        else:
            rejected.append((index, "entry is not an identity dict"))
    converted = instance_specs(list(identities.values()), args.jobs)
    identity_of = {}
    for index, (spec, reason) in zip(identities, converted):
        if spec is None:
            rejected.append((index, reason))
        elif spec.instance_id not in seen:
            seen.add(spec.instance_id)
            specs.append(spec)
            identity_of[spec.instance_id] = identities[index]
    specs, held = shipped_specs(specs, identity_of)
    for spec in sorted(held, key=lambda s: (s.dtype, s.instance_id)):
        print(
            f"held back [{spec.direct_variant} {spec.dtype} {spec.instance_id}]: "
            + (
                "only a held-back family launches it"
                if _is_helper(spec)
                else "the installed ranker has no code for its family"
            ),
            file=sys.stderr,
        )
    specs.sort(key=lambda s: (s.dtype, s.instance_id))
    rejected.sort()
    for index, reason in rejected:
        print(f"unsupported instance [{index}]: {reason}", file=sys.stderr)
    if rejected and not args.skip_unsupported:
        print(
            f"{len(rejected)} unsupported instance(s); nothing written", file=sys.stderr
        )
        return 1
    if not specs:
        print("no supported instances; nothing written", file=sys.stderr)
        return 1
    sources = ", ".join(path.name for path in args.instances)
    header = (
        f"# Generated by tools/make_conv_wgrad_aot_config.py from {sources}; "
        "do not edit by hand.\n"
    )
    config = build_config(specs, args.engine_name, args.authored_subpath, args.sharding)
    args.output.write_text(header + dump_config(config), newline="")
    print(
        f"{len(specs)} instance(s) written to {args.output} "
        f"({len(entries) - len(rejected) - len(specs) - len(held)} duplicate(s), "
        f"{len(rejected)} unsupported, {len(held)} held back)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
