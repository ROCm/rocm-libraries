#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Turn rocKE AOT backward-weight conv instances into a wgrad AOT engine config.

One engine per ``--arch`` (:func:`arches`, the adapter's
``builders.common.convolution_backward_filter.TARGETS``):
``hipkernel:Gfx950ConvWgradAot`` (the default) and
``hipkernel:Gfx1250ConvWgradAot``. The input is JSON lists of rocKE
``KernelIdentity`` dicts (or objects carrying one under ``"identity"``); the
output is a packaged-dialect generator config, followed by a
``--stabilize-ids`` step. The YAML dumper, variant layout and id derivation are
the conv AOT tools' shared ones (``conv_aot_common.py``), with the engine as
its own product engine: kernel ids are ``uuid5(INSTANCE_UUID_NAMESPACE,
instance_id)`` and the bundle names its own native symbols (no
``native_symbols_from``).

Every entry must be a wgrad identity of the engine's arch in fp16 or bf16 that the
packaged launch runs: an implicit-GEMM identity of the wgrad AOT sweep
(``benchmarks/common/kernel_sweep.py``), including a ``two_stage`` one -- the
Stage 2 fold (``direct_wgrad_reduce``) is packaged alongside it, not refused --
or a wgrad identity of the direct sweep
(``benchmarks/common/direct_kernel_sweep.py``) of one of the arch's packaged
direct families (its ``TARGETS`` entry), including the fold helper
(``direct_wgrad_fold``) its folded families need and the reduce helper its
fp32-dW families need. The helpers are
packaged as kernels of their own family (``kernel_family`` 2) that the kernel
matcher never admits; the dispatch handler loads them from the same pack.
Anything else is listed with its reason and the tool exits non-zero, unless
``--skip-unsupported`` is given.

An engine's shipped catalog is ``configs/<arch>_conv_wgrad_aot_<dtype>.instances.json``,
written by ``tools/enumerate_conv_wgrad_aot_instances.py``::

    python tools/make_conv_wgrad_aot_config.py --arch "$ARCH" --rocke-root "$ROCKE" \\
        --instances configs/"$ARCH"_conv_wgrad_aot_{fp16,bf16}.instances.json \\
        --output "$WORK"/wgrad_aot.yaml
    python generate.py --config "$WORK"/wgrad_aot.yaml --output-dir "$GENERATED" --force
    python tools/make_conv_wgrad_aot_config.py --arch "$ARCH" \\
        --stabilize-ids "$GENERATED"/<...>/*.kdp.json

The catalog is split into packs (:data:`SHARDINGS`, default :func:`default_sharding`):
on gfx950 one per dtype and implicit-GEMM pipeline plus one per dtype for the
direct and helper kernels; on gfx1250 one per dtype, since its direct families
share the reduce helper with the two-stage implicit-GEMM instances, and a helper
is looked up in its caller's own pack.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402
import launch_surface  # noqa: E402

#: The engine built when no ``--arch`` is given.
DEFAULT_ARCH = "gfx950"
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


def arches() -> tuple:
    """The architectures with a packaged wgrad engine: the adapter's ``TARGETS``,
    in its order. rocKE must already be bound (:func:`_bind_rocke`)."""
    return tuple(_adapter().TARGETS)


def _target(arch: str):
    """The adapter's ``TARGETS[arch]``; a ValueError for an arch it does not package."""
    adapter = _adapter()
    if arch not in adapter.TARGETS or arch not in adapter.SPEC_CLASSES:
        raise ValueError(f"no packaged wgrad engine for arch {arch!r}")
    return adapter.TARGETS[arch]


def product_engine(arch: str = DEFAULT_ARCH) -> str:
    """``arch``'s shipped wgrad engine, its own product engine (ids are uuid5 of
    instance_id): the adapter's ``TARGETS[arch].engine``."""
    return _target(arch).engine


def adapter_builder(arch: str = DEFAULT_ARCH) -> str:
    """The adapter's typed builder ``arch``'s kernels are built by,
    ``build_<arch>_conv_wgrad_aot``; a ValueError when the adapter lacks it."""
    _target(arch)
    name = f"build_{arch}_conv_wgrad_aot"
    if not callable(getattr(_adapter(), name, None)):
        raise ValueError(f"the adapter has no builder {name} for arch {arch!r}")
    return name


def _spec_cls(arch: str = DEFAULT_ARCH):
    """The adapter's spec class of ``arch``'s engine (``SPEC_CLASSES``), read once
    rocKE is bound."""
    _target(arch)
    return _adapter().SPEC_CLASSES[arch]


def _adapter():
    import builders.common.convolution_backward_filter as adapter

    return adapter


def kernel_uuid(
    instance_id: str, engine_name: str | None = None, arch: str = DEFAULT_ARCH
) -> str:
    """:func:`conv_aot_common.kernel_uuid` with ``arch``'s engine as the product
    (and, by default, as ``engine_name``)."""
    product = product_engine(arch)
    return _common.kernel_uuid(instance_id, engine_name or product, product)


def stabilize_ids(
    kdp_path: Path, engine_name: str | None = None, arch: str = DEFAULT_ARCH
) -> int:
    """:func:`conv_aot_common.stabilize_ids` with ``arch``'s engine as the
    product (and, by default, as ``engine_name``)."""
    product = product_engine(arch)
    return _common.stabilize_ids(kdp_path, engine_name or product, product)


# ---------------------------------------------------------------------------
# Field layout -- derived from the spec dataclass itself (never hand-copied,
# so it cannot drift from the adapter it packages).
# ---------------------------------------------------------------------------


def _field_names(arch: str = DEFAULT_ARCH) -> list[str]:
    import dataclasses

    return [f.name for f in dataclasses.fields(_spec_cls(arch))]


def spec_order(arch: str = DEFAULT_ARCH) -> tuple:
    """The implicit-GEMM descriptor's required fields, in declaration order:
    everything up to and including ``two_stage`` (the direct/helper-only
    fields -- ``kernel_family`` on -- start right after it)."""
    names = _field_names(arch)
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


def direct_spec_order(arch: str = DEFAULT_ARCH) -> tuple:
    return spec_order(arch) + DIRECT_SPEC_ORDER_SUFFIX


def _knob_fields(arch: str = DEFAULT_ARCH) -> dict:
    """Every per-variant knob field (after DIRECT_FIELDS), each defaulting to
    0: the adapter's own ``KNOB_DEFAULTS`` of ``arch``'s spec class, not a
    second list that could drift from it."""
    return dict(_spec_cls(arch).KNOB_DEFAULTS)


def _direct_variant_fields(arch: str = DEFAULT_ARCH) -> dict:
    """Per direct/helper variant, the knob fields it states, in KMD order
    (the adapter's own ``DIRECT_KNOBS`` of ``arch``'s spec class)."""
    order = list(_knob_fields(arch))
    out = {}
    for variant, mapping in _spec_cls(arch).DIRECT_KNOBS.items():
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


def _implicit_extra_fields(arch: str = DEFAULT_ARCH) -> tuple:
    """Implicit-GEMM fields past the shared ones (the spec class's
    ``IMPLICIT_EXTRA_FIELDS``: gfx1250's async loader chunk widths), each an
    int defaulting to 0, after the knobs in the KMD."""
    return tuple(_spec_cls(arch).IMPLICIT_EXTRA_FIELDS)


def _int_fields(arch: str = DEFAULT_ARCH) -> tuple:
    return tuple(
        f
        for f in direct_spec_order(arch)
        + tuple(_knob_fields(arch))
        + _implicit_extra_fields(arch)
        if f not in _STRING_FIELDS
    )


#: The UED knobs: every KMD field that tunes a kernel, so the ranking model can
#: tell apart the instances one problem admits. Left out: the fields that only
#: restate the problem the instance was matched to (dtype, layout, the direct
#: filter/stride/pad/dilation/cpg/kpg), the constants (wave_size) and
#: instance_id.
def engine_knobs(arch: str = DEFAULT_ARCH) -> tuple:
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
    return fixed + tuple(_knob_fields(arch)) + (ATOMIC_16BIT_FIELD,)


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


#: The generator variant names: the implicit-GEMM one, then one per direct and
#: helper variant, after the engine's ``{arch}``.
IMPLICIT_VARIANT_NAME = "{arch}_conv_wgrad_aot_{dtype}_{instance_id}"
_DIRECT_VARIANT_NAMES = {
    "direct_wgrad": "{arch}_conv_wgrad_aot_direct_{dtype}_{instance_id}",
    "direct_wgrad_tiled": "{arch}_conv_wgrad_aot_tiled_{dtype}_{instance_id}",
    "direct_wgrad_dw": "{arch}_conv_wgrad_aot_dw_{dtype}_{instance_id}",
    "direct_wgrad_dw_cols": "{arch}_conv_wgrad_aot_dw_cols_{dtype}_{instance_id}",
    "direct_wgrad_dw_mfma": "{arch}_conv_wgrad_aot_dw_mfma_{dtype}_{instance_id}",
    "direct_wgrad_gather": "{arch}_conv_wgrad_aot_gather_{dtype}_{instance_id}",
    "direct_wgrad_grouped_mfma": "{arch}_conv_wgrad_aot_grouped_mfma_{dtype}_{instance_id}",
    "direct_wgrad_wmma": "{arch}_conv_wgrad_aot_wmma_{dtype}_{instance_id}",
    "direct_wgrad_grouped_wmma": "{arch}_conv_wgrad_aot_grouped_wmma_{dtype}_{instance_id}",
    "direct_wgrad_small_c": "{arch}_conv_wgrad_aot_small_c_{dtype}_{instance_id}",
    "direct_wgrad_small_k": "{arch}_conv_wgrad_aot_small_k_{dtype}_{instance_id}",
    "direct_depthwise_wgrad": "{arch}_conv_wgrad_aot_depthwise_{dtype}_{instance_id}",
    "direct_depthwise_wgrad_wmma": "{arch}_conv_wgrad_aot_depthwise_wmma_{dtype}_{instance_id}",
    "direct_wgrad_fold": "{arch}_conv_wgrad_aot_fold_{dtype}_{instance_id}",
    "direct_wgrad_reduce": "{arch}_conv_wgrad_aot_reduce_{dtype}_{instance_id}",
}


def _variant_name(template: str, arch: str) -> str:
    """``template`` with the engine's arch filled in (the dtype and instance id
    stay for the generator)."""
    return template.replace("{arch}", arch)


def kmd_fields(arch: str = DEFAULT_ARCH) -> list:
    """The KMD: SPEC_ORDER required, then the direct fields and knobs with
    defaults."""
    int_fields = _int_fields(arch)
    return (
        [
            {"name": name, "type": "int" if name in int_fields else "string"}
            for name in spec_order(arch)
        ]
        + [
            {
                "name": name,
                "type": "int" if name in int_fields else "string",
                "default_value": default,
                "builder_default": True,
            }
            for name, default in {
                **DIRECT_FIELDS,
                **_knob_fields(arch),
                **{name: 0 for name in _implicit_extra_fields(arch)},
            }.items()
        ]
        + [{"name": ATOMIC_16BIT_FIELD, "type": "int", "default_value": 0}]
    )


# ---------------------------------------------------------------------------
# Identity -> spec
# ---------------------------------------------------------------------------


def instance_spec(identity_dict: dict, arch: str = DEFAULT_ARCH):
    """``(spec, "")`` for a supported identity of ``arch``'s engine -- an
    instance of its spec class -- else ``(None, reason)``."""
    from benchmarks.common.kernel_cache import KernelIdentity

    identity = KernelIdentity.from_dict(identity_dict)
    if identity.arch != arch:
        return (
            None,
            f"not an identity of the {arch} wgrad engine (arch {identity.arch!r})",
        )
    if identity.is_direct:
        return _direct_instance_spec(identity)
    return _implicit_instance_spec(identity)


def instance_specs(identities: list, jobs: int = 1, arch: str = DEFAULT_ARCH) -> list:
    """:func:`instance_spec` of each identity on ``arch``, in order, over ``jobs``
    forked workers."""
    return _common.map_identities(
        functools.partial(instance_spec, arch=arch), identities, jobs
    )


def _checked(spec):
    adapter = _adapter()
    ok, reason = adapter.supports_conv_wgrad_aot(spec)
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
    values = {name: getattr(identity, name) for name in _IMPLICIT_CARRIED}
    values.update({name: int(getattr(identity, name)) for name in _IMPLICIT_FLAGS})
    extra = _implicit_extra_fields(identity.arch)
    values.update({name: getattr(identity, name) for name in extra})
    if identity.async_dma and extra:
        # The async copy picks its own A/B widths; the identity leaves them unset.
        for name in ("vector_size_a", "vector_size_b"):
            if values[name] is None:
                values[name] = 0
    spec = _spec_cls(identity.arch)(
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
    spec = _spec_cls(identity.arch)(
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


def unranked_direct_variants(arch: str = DEFAULT_ARCH) -> frozenset:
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
    (test-time) check that fails first. gfx950 only: gfx1250's ranker is
    trained on its own catalog."""
    if arch != "gfx950":
        return frozenset()
    return _adapter().PROVIDER_HELD_DIRECT_VARIANTS


def _is_helper(spec) -> bool:
    return spec.kernel_family == _adapter().KERNEL_FAMILY_WGRAD_HELPER


def shipped_specs(specs: list, identity_of: dict, arch: str = DEFAULT_ARCH) -> tuple:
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
    unranked = unranked_direct_variants(arch)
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


def default_sharding(arch: str = DEFAULT_ARCH) -> str:
    """``arch``'s default sharding: ``pipeline`` on gfx950; ``dtype`` on gfx1250,
    whose direct families reduce their fp32 copies through the same helper
    binaries as its two-stage implicit-GEMM instances (a helper serves only the
    callers of its own pack, so the pipeline sharding would split them)."""
    return "pipeline" if arch == "gfx950" else "dtype"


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
    # The one-replica reduce is the cast of an fp32-dW direct instance, so it lives in
    # "_direct" with its callers; build_config refuses a catalog whose direct and
    # two-stage instances share a reduce helper (it would land in one pack only).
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
    """Raise ``ValueError`` when a reduce helper would land in another pack
    than one of its callers under the pipeline sharding: a two-stage
    implicit-GEMM instance at the tiled cast's replica count (:func:`shard_name`
    puts that helper in the ``_direct`` pack), or a direct instance reducing its
    fp32 copies at any other replica count (that helper is in the ``_implicit``
    pack). The C++ HelperRegistry (keyed by the pack both were loaded from)
    would drop the instance without a word."""
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    adapter = _adapter()
    cast = adapter.TILED_CAST_WS_REPLICAS
    split = sorted(
        s.instance_id
        for s in specs
        if not s.is_direct and s.two_stage and wgrad_ws_replicas(s.ws_replicas) == cast
    )
    split += sorted(
        s.instance_id
        for s in specs
        if s.is_direct
        and not s.is_helper
        and adapter._fp32_dw_replicas(s) not in (0, cast)
    )
    if split:
        raise ValueError(
            f"instance(s) {split} need a reduce helper the pipeline sharding "
            "packs away from them: pick another replica count or shard by dtype"
        )


def build_config(
    specs: list,
    engine_name: str | None = None,
    authored_subpath: str = "",
    sharding: str | None = None,
    arch: str = DEFAULT_ARCH,
) -> dict:
    """The generator config for ``specs`` (already validated, de-duplicated,
    all of ``arch``'s engine). ``sharding`` defaults to :func:`default_sharding`."""
    engine_name = engine_name or product_engine(arch)
    sharding = sharding or default_sharding(arch)
    metadata = list(
        direct_spec_order(arch)
        + tuple(_knob_fields(arch))
        + _implicit_extra_fields(arch)
    )
    direct_variant_fields = _direct_variant_fields(arch)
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
            variants.append(
                _variant(
                    _variant_name(IMPLICIT_VARIANT_NAME, arch),
                    spec_order(arch) + _implicit_extra_fields(arch),
                    implicit,
                )
            )
        for variant_name in _DIRECT_VARIANT_NAMES:
            members = [
                s
                for s in shards[shard]
                if s.is_direct and s.direct_variant == variant_name
            ]
            if members:
                order = direct_spec_order(arch) + direct_variant_fields.get(
                    variant_name, ()
                )
                variants.append(
                    _variant(
                        _variant_name(_DIRECT_VARIANT_NAMES[variant_name], arch),
                        order,
                        members,
                    )
                )
        packs.append(
            {
                "name": shard,
                "arch": [arch],
                "kernel_defaults": {
                    "kind": "rocke",
                    "source": ADAPTER_SOURCE,
                    "builder": adapter_builder(arch),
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
        "knobs": list(engine_knobs(arch)),
        # Every plan replays from a captured graph (each engine's integration
        # suite runs a capture case).
        "behavior_notes": ["supports_graph_capture"],
        "heuristic": "native",
    }
    return {
        "dialect": "packaged",
        "authored_subpath": authored_subpath or f"rocKE/{engine_slug(engine_name)}",
        "engine": engine,
        "kmd_fields": kmd_fields(arch),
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
        "--arch",
        default=DEFAULT_ARCH,
        help="The engine to build, by architecture (the adapter's TARGETS; "
        "default: %(default)s).",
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
        "derives (default: the --arch engine).",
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
        default=None,
        help="How the catalog is split into packs, one KDP each (default: "
        "pipeline on gfx950, dtype on gfx1250).",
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
    try:
        _target(args.arch)
    except ValueError as exc:
        parser.error(str(exc))
    args.engine_name = args.engine_name or product_engine(args.arch)

    if args.stabilize_ids:
        for kdp in args.stabilize_ids:
            count = stabilize_ids(kdp, args.engine_name, args.arch)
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
    converted = instance_specs(list(identities.values()), args.jobs, args.arch)
    identity_of = {}
    for index, (spec, reason) in zip(identities, converted):
        if spec is None:
            rejected.append((index, reason))
        elif spec.instance_id not in seen:
            seen.add(spec.instance_id)
            specs.append(spec)
            identity_of[spec.instance_id] = identities[index]
    specs, held = shipped_specs(specs, identity_of, args.arch)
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
    config = build_config(
        specs, args.engine_name, args.authored_subpath, args.sharding, args.arch
    )
    args.output.write_text(header + dump_config(config), newline="")
    print(
        f"{len(specs)} instance(s) written to {args.output} "
        f"({len(entries) - len(rejected) - len(specs) - len(held)} duplicate(s), "
        f"{len(rejected)} unsupported, {len(held)} held back)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
