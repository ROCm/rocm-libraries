# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Generate (or verify) the authored descriptors for one arch's FlyDSL kernels.

Usage:
    python gen_descriptors.py --arch gfx11-generic
    python gen_descriptors.py --arch gfx11-generic --check     # verify, write nothing

**Generated, not hand-written, and checked in.** Every field is derived from
``<content>/<op>/<arch>/manifest.json`` and the code objects it names, so a
descriptor cannot disagree with the object it describes. ``<content>`` is
FlyDSL's producer folder under the provider's production descriptor root
(``generators._flydsl_env.CONTENT_DIR``), the same root rocKE's bundles are
authored in.

**We author the input form; the shared packer produces the shipped form.** Each
UKD is ``kind: "hsaco"`` and names its object, which sits beside it, by file
name. At build time the packer that packs every other bundle in the root
resolves the object, packs it into the per-arch
``hip_kernel_provider_<arch>.kpack``, reads the argument signature out of the
object, and rewrites the UKD to ``kind: "kpack"``. So the archive path, TOC key
and signature are deliberately *not* written here: the packer derives all three
from the object and is the single place they are computed, for FlyDSL as for
every other producer.

**The packer checks neither an object's bytes nor its target processor**; it
packs what a UKD names into every shard the UKD's ``arch`` lists. Both checks
live here instead, and ``--check`` runs before every pack: each object must hash
to its manifest's SHA256, its ``amdhsa.target`` must be the arch its directory
names, and for a generic target its ELF ``e_flags`` must carry that generic
machine.

**Generic targets.** ``<arch>`` may be an LLVM generic target
(``gfx11-generic``): one object set that runs on every member of the family
(``generators/arch_families.json``). Its KDP and UKDs then list every member in
``arch``, so the packer copies the same bytes into each member's own shard and
each device finds them under its own ``gcnArchName`` -- no runtime support for
generic names is needed.

Layout, per op:

* ``<content>/<op>/`` -- the descriptors shared by every arch: metadata schema,
  engine, heuristic, dispatch and the kernel-scoped matcher. One copy, so the
  authored root holds each id once.
* ``<content>/<op>/<arch>/`` -- that arch's pack (KDP), one UKD per object, and
  the objects themselves with ``manifest.json``: generated content, stored with DVC.
  Its readable summary, ``<arch>.SOURCE.md``, sits beside the folder.

**The split engine** (``hipkernel:flydsl_sdpa_bwd_split``) is slotted (RFC 0021). Its three
slots are the ops ``sdpa_bwd_prep``, ``sdpa_bwd_dkdv`` and ``sdpa_bwd_dq`` (``SPLIT_SLOT_OPS``),
each keeping its own manifest and content folder. A slot op's folder holds the slot's KMD,
UDD and kernel matcher (the symbols are ``hipkernel.flydsl_sdpa_bwd_split.<slot>.*``), and
its arch pack is a KDP 1.1 naming the slot. The engine's one UED 1.1 lives in the
descriptor-only folder ``<content>/sdpa_bwd_split/`` (no objects, no manifest): the slots,
each with its KMD and its knobs (the tuning fields plus the op's ``ALTERNATIVE_KNOBS``), the
shared workspace token and the native graph match, and none of the members a slotted UED may not carry. It is derived whenever an
arch holds the content of the slot ops, and then of all three.

``--check`` re-derives the documents and compares them to what is checked in,
then runs the packer's own authoring validator over the whole FlyDSL folder.

``--refresh-default-contracts`` migrates restored KDP specialization declarations
when a shared KMD adds defaulted fields. It requires every other descriptor byte
to match regeneration and never changes kernel metadata, manifests or objects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "descriptor-packaging" / "python"))
sys.path.insert(0, str(_HERE))

from hkp_pack.generic_targets import DEFAULT_TABLE_PATH, GenericTargets  # noqa: E402
from hkp_pack.descriptors import (  # noqa: E402
    HkpPackError,
    load_flat_input,
    type_from_filename,
)

from generators import _arch_families as families  # noqa: E402
from generators._codeobject import (  # noqa: E402
    GeneratorError,
    describe,
    verify_arch,
    verify_generic,
)
from generators._flydsl_env import CONTENT_DIR  # noqa: E402
from generators._manifest import inputs_digest  # noqa: E402
from generators._gfx1250_codeobject import verify_launch, verify_target  # noqa: E402
from generators._instances import GFX1250_BWD_D128_TDM_RING_POLICY  # noqa: E402
from generators._instances import GFX1250_BWD_D64_MQA_MERGES  # noqa: E402
from generators._instances import GFX1250_BWD_DIRECT_SCHEDULES  # noqa: E402
from generators._instances import GFX1250_BWD_FP16_D256_MQA_MERGES  # noqa: E402
from generators._instances import GFX1250_BWD_FP32_HEAD_MERGES  # noqa: E402
from generators._sdpa_bwd_spec import U2_SYMBOLS, Spec, knobs_of  # noqa: E402

# Descriptor schema version, as the loader spells it: UKD_VERSION_MAJOR = 1,
# UKD_VERSION_MINOR = 0 (DescriptorLoader.hpp:288-289).
DESCRIPTOR_VERSION = "1.0"
# The graph schema each engine's matcher understands, its UED's `sdk_version`: the ingestor
# declines a graph whose schema floor (hipDNN's PluginVersionConstants.hpp,
# computeMinimumEnginePluginApiVersion) is above it before the matcher runs. An op absent
# here stays at the baseline (1.0.0).
#
# * RMSNorm reads a runtime pass-by-value epsilon: K_PASS_BY_VALUE_MIN_API_VERSION, 1.2.0.
# * The forward SDPA engines read or gate the graph fields through
#   K_CU_SEQ_LEN_MIN_API_VERSION (1.6.0):
#   overridable shapes (1.1.0, declined), runtime pass-by-value tensors (1.2.0), ragged
#   tensors and declared alignments (1.3.0), ragged offset multipliers (1.4.0), cumulative
#   sequence lengths (1.6.0, declined; 1.5.0 added no graph field). COVERAGE.md's
#   "Graph schema" lists the gate for each field.
SDPA_OPS = (
    "sdpa_rdna",
    "sdpa_rdna_decode",
    "sdpa_cdna",
    "sdpa_cdna_dualwave",
    "sdpa_cdna_decode",
    "sdpa_aiw",
    "sdpa_gfx1250",
    "sdpa_gfx1250_prefill",
)
PASS_BY_VALUE_SDK_VERSION = "1.2.0"
SDPA_SDK_VERSION = "1.6.0"
# The backward matchers handle or decline dSink, RNG dump, and deterministic requests
# (K_SDPA_BWD_EXTENSIONS_MIN_API_VERSION). Cumulative sequence lengths are forward-only.
SDPA_BWD_SDK_VERSION = "1.7.0"
SDK_VERSION_BY_OP: dict[str, str] = {
    "rmsnorm": PASS_BY_VALUE_SDK_VERSION,
    **{op: SDPA_SDK_VERSION for op in SDPA_OPS},
    "sdpa_bwd_split": SDPA_BWD_SDK_VERSION,
    "sdpa_bwd_merged": SDPA_BWD_SDK_VERSION,
    # Q1 decode serves dense and used-length graphs with baked scale and
    # explicit operand alignment (RFC 0008), but no ragged operands.
    "sdpa_bwd_decode": "1.3.0",
}
# Ops whose engines carry `supports_graph_capture` (capture-safe with default settings,
# benchmarking off). Capture and graph replay are bit-exact on gfx950 (CDNA ops), on
# gfx1152 (sdpa_rdna, sdpa_rdna_decode) and on gfx1201 (the RDNA ops and sdpa_aiw). The
# note is engine-level: capture legality is a property of the shared host dispatch path
# (GenericPlan -> pack launch()), so it holds for every target an engine's objects ship
# for. A launch() enqueues only kernels and async memsets on the handle's stream -- the
# SDPA head-pad copies, the dropout-mask and RNG-dump kernels, sdpa_aiw's fill kernel and the
# zero-bias and by-value-seed memsets included -- with no allocation, no synchronization
# and no host read of device data. The SDPA backward engines (sdpa_bwd_merged,
# sdpa_bwd_split) enqueue only kernels and async seed-word memsets on the handle's stream;
# the integration graph-capture lanes verify them on gfx950 (merged, split) and gfx1101
# (split).
GRAPH_CAPTURE_OPS: tuple[str, ...] = (
    "rmsnorm",
    "rmsnorm_bwd",
    "sdpa_cdna",
    "sdpa_cdna_dualwave",
    "sdpa_cdna_decode",
    "sdpa_rdna",
    "sdpa_rdna_decode",
    "sdpa_aiw",
    "sdpa_gfx1250",
    "sdpa_gfx1250_prefill",
    "sdpa_bwd_merged",
    "sdpa_bwd_split",
    "sdpa_bwd_direct",
    "sdpa_bwd_selective",
    "sdpa_bwd_decode",
)
# Ops whose engines author `numerical_notes: []`, the claim that the engine's results are
# bit-for-bit repeatable (no NONDETERMINISTIC note). The claim is per engine and holds for
# every plan, knob setting and target the engine ships; membership needs a launch-structure
# proof from the kernel source (no atomics, fixed reduction order, no data-dependent split)
# and a passing repeat-bitwise device test on each shipped arch family. An op outside the
# set authors no `numerical_notes` key at all: an absent key is not a claim and reads as
# NONDETERMINISTIC.
DETERMINISTIC_OPS: tuple[str, ...] = (
    "sdpa_cdna_dualwave",
    "sdpa_cdna_decode",
    "sdpa_rdna_decode",
    "sdpa_bwd_merged",
    "sdpa_bwd_split",
)
# The operation families (RFC 0028 opcodes) each engine's UED lists under `operations`: the
# node type its graph matcher anchors on. The head-pad and dropout-mask helpers serve no
# graph; they are tagged `sdpa` so that only an SDPA graph completes them. An op absent
# here authors no `operations` key.
OPERATIONS_BY_OP: dict[str, tuple[str, ...]] = {
    "rmsnorm": ("rmsnorm",),
    "rmsnorm_bwd": ("rmsnorm_bwd",),
    **{op: ("sdpa",) for op in SDPA_OPS},
    "sdpa_head_pad": ("sdpa",),
    "sdpa_dropout_mask": ("sdpa",),
    "sdpa_bwd_merged": ("sdpa_bwd",),
    "sdpa_bwd_split": ("sdpa_bwd",),
    "sdpa_bwd_direct": ("sdpa_bwd",),
    "sdpa_bwd_selective": ("sdpa_bwd",),
    "sdpa_bwd_decode": ("sdpa_bwd",),
}
# The ops whose UED states `operations_match: "only"` (RFC 0028 section 6): an engine
# whose graph matcher accepts a single node of its family, so a graph holding any other
# family never completes it. An op absent here authors no `operations_match` key, which
# the loader reads as "any".
OPERATIONS_MATCH_BY_OP: dict[str, str] = {
    "rmsnorm": "only",
    "rmsnorm_bwd": "only",
}

# The slotted descriptor formats (RFC 0021 section 9): a KDP is 1.1 only when slotted.
# A UED takes the lowest version its members need (RFC 0028 section 2.2): OPERATIONS_VERSION
# when it carries `operations`, else SLOTTED_VERSION when slotted, else DESCRIPTOR_VERSION.
# Every other document stays at DESCRIPTOR_VERSION.
SLOTTED_VERSION = "1.1"
OPERATIONS_VERSION = "1.2"


def tag_operations(ued: dict[str, Any], op: str) -> None:
    """Append the op's `operations` (OPERATIONS_BY_OP) and, when set, its
    `operations_match` (OPERATIONS_MATCH_BY_OP) as the UED's last keys, and restate its
    version by the rule above."""
    if op in OPERATIONS_BY_OP:
        ued["operations"] = list(OPERATIONS_BY_OP[op])
        if op in OPERATIONS_MATCH_BY_OP:
            ued["operations_match"] = OPERATIONS_MATCH_BY_OP[op]
        ued["version"] = OPERATIONS_VERSION


# The slotted split engine: its descriptor-only content folder, and the ops that are its
# slots in declaration (launch) order. A slot is named as its op minus the common prefix.
SPLIT_ENGINE = "sdpa_bwd_split"
BWD_POLICY_FIELD = "bwd_policy"
SPLIT_SLOT_OPS = ("sdpa_bwd_prep", "sdpa_bwd_dkdv", "sdpa_bwd_dq")
SPLIT_SHARED_WORKSPACE = "ws.bytes"
GFX1250_BWD_DECODE = "sdpa_bwd_decode"
DECODE_SLOT = "decode"
# The ops whose rows may be multi-launch beyond the usual set: a row whose launches are not its op's usual ones is authored in its own
# pack, on its own dispatch (RFC 0021: a pack's launch set is uniform). A dQ or merged row that stores dB through the dBias reduce is the
# ``reduce`` pack of its op, launched as a ``dbias_reduce`` entry of its ``sources`` (a standalone companion object on gfx11, a second
# kernel of the row's own object on gfx950); a dK-only row of the value-head split (``u2=dk``), which launches its dV-only partner beside
# it, is the ``u2`` pack of dkdv; a V-head dQ row (``u2=dq``), whose kernel takes ``num_head_v``, is the ``u2`` pack of dq; a sink-twin
# prep row (``sink=1``), which launches the dSink reduce after the twin, is the ``sink`` pack of prep.
# Per op: the dispatch suffix of each pack (its dispatch symbol ``<symbols>_<suffix>``, its UDD ``<stem>_<suffix>.udd.json``) and the
# stem of its file ``<arch>.<stem>.kdp.json``; ``extra_pack`` names the pack a row belongs to.
EXTRA_PACKS = {
    "sdpa_bwd_prep": {"sink": "sink"},
    "sdpa_bwd_dq": {"reduce": "reduce", "u2": "dq_u2", "split_kv": "dq_split_kv"},
    "sdpa_bwd_dkdv": {"u2": "u2", "c2": "c2", "split_q": "dkdv_split_q"},
    "sdpa_bwd_merged": {"reduce": "reduce"},
}
# The companion roles (the first field of a companion's ``spec``): the standalone dBias reduce of a gfx11 dQ row (the reduce of a
# gfx950 dQ or merged row is a second kernel of the row's own object, so it has no manifest entry), and the padded-row zeroing launched after the gradient launches of every dQ and merged row (``generators/gen_sdpa_bwd_tailzero.py``).
REDUCE_ROLE = "dbias_reduce"
TAILZERO_ROLE = "tailzero"
# The V-head tail-zero object, the ``tailzero`` launch of a dQ row of the value-head split (``u2=dq``); and the dV-only dK/dV object
# (``u2=dv``), the second launch of its dK-only partner. Neither is a KMD kernel of its own.
TAILZERO_HV_ROLE = "tailzero_hv"
DVONLY_ROLE = "dvonly"
# The dSink reduce (``generators/gen_sdpa_bwd_dsink_reduce.py``): the second launch of a sink-twin prep row (``sink=1``), after the twin
# has written the per-row sink terms. It is the product of a content op of its own, ``sdpa_bwd_dsink_reduce``, whose objects no row of
# any slot is (``COMPANION_ONLY_OPS``); a prep row names its object of the row's dtype by a path into that op's folder, as the
# merged rows name the dQ tail-zero objects. The prep manifest therefore carries no companion and its digest is the prep op's alone.
DSINK_REDUCE_ROLE = "dsink_reduce"
SPLIT_REDUCE_ROLE = "split_reduce"
COMPANION_ONLY_OPS = ("sdpa_bwd_dsink_reduce",)
# The launches of a row, in launch order, and the ops whose rows are launched through ``sources``: the op's own object first, then
# its dBias reduce when it has one, then the tail-zero companion. A dQ row that stores no dB is ``{dq, tailzero}`` and a merged row
# without a reduce is ``{merged, tailzero}``; with a reduce they are ``{dq, dbias_reduce, tailzero}`` and ``{merged, dbias_reduce, tailzero}``.
MAIN_LAUNCH = {"sdpa_bwd_dq": "dq", "sdpa_bwd_merged": "merged"}
# The same, with the ops whose rows are multi-launch only in their extra pack (a dK-only row launches ``dkdv`` then ``dvonly``).
LAUNCH_NAME = {**MAIN_LAUNCH, "sdpa_bwd_dkdv": "dkdv", "sdpa_bwd_prep": "prep"}
# The packed-tile bound the engines enforce (``PACK_MAX_BLOCK_Q`` in ``FlydslSdpaBwdNativeShared.hpp``), read from the header at
# generation time. The ops whose ``gqa_pack`` rows carry a resolved ``block_q``, which must be in ``(0, bound]``.
NATIVE_SHARED_HEADER = (
    _HERE.parent
    / "src"
    / "engines"
    / "kernel_ingestor_engine"
    / "packs"
    / "FlydslSdpaBwdNativeShared.hpp"
)
PACKED_TILE_OPS = ("sdpa_bwd_dkdv", "sdpa_bwd_merged")


def pack_max_block_q() -> int:
    """``PACK_MAX_BLOCK_Q`` of the engines' shared header."""
    text = NATIVE_SHARED_HEADER.read_text(encoding="utf-8")
    match = re.search(r"\bPACK_MAX_BLOCK_Q\s*=\s*(\d+)\s*;", text)
    if match is None:
        raise HkpPackError(f"no PACK_MAX_BLOCK_Q definition in {NATIVE_SHARED_HEADER}")
    return int(match.group(1))


def companion_identity(companion: dict[str, Any]) -> tuple[str, str]:
    """``(role, dtype)`` of a manifest ``companions`` entry, from its ``spec`` (``<role>,<dtype>[,...][;arch=<arch>]``)."""
    role, dtype = companion["spec"].split(";")[0].split(",")[:2]
    return role, dtype


def slot_of(op: str) -> str | None:
    """The RFC 0021 slot a content op owns, or None if unslotted."""
    if op == GFX1250_BWD_DECODE:
        return DECODE_SLOT
    return op.removeprefix("sdpa_bwd_") if op in SPLIT_SLOT_OPS else None


MANIFEST_NAME = "manifest.json"

# `metadataValueFromJson` (DescriptorLoader.hpp:523) accepts bool/int/float/
# string/int-list and *fails on null*, so "this kernel reads N at runtime"
# cannot be spelled the way the manifest spells it. 0 is the sentinel: no shape
# is ever 0 rows, and the matcher reads it as "generic, accepts any N".
GENERIC_N = 0

# Manifest knobs carried as null when not baked in. Only these may take the
# `GENERIC_N` sentinel; a null anywhere else is a generator bug, not a tier.
SHAPE_KNOBS = {"N", "head_dim", "head_dim_v"}

# **What a knob is.** A knob is a performance alternative with overlapping coverage: two
# kernels that serve the same graph and differ in it are interchangeable, and autotune
# chooses between them. A knob is never a feature field, one that decides whether a kernel
# serves a graph at all (dtype, causal or window, dropout, has_bias, the reduce kernel).
# The runtime also requires the kernels that serve one graph to have distinct knob tuples
# (GenericPlanBuilder's enumeration), so a field that tells apart kernels serving the same
# graph must be a knob, whatever else it is; ALTERNATIVE_KNOBS (SDPA backward) and
# FORWARD_ALTERNATIVE_KNOBS (SDPA forward) below list those per op.
#
# Fields the graph fixes rather than the tuner choosing. They belong in the
# metadata schema -- the matcher needs every one of them to pick a variant --
# but not in the engine's `knobs` list, which names what autotune may vary.
# Offering the tuner a dtype or a row length it cannot legally change would
# have it search a space where all but one point fails to match.
#
# Per op: `N` is RMSNorm's row width; `head_dim`, `head_dim_v` and `causal` are what
# an SDPA graph asks for, and on CDNA so is the kernel family, which the target arch
# fixes. `has_bias`, `has_sink`, `has_dropout` and the bias forms (`bias_f32`, `bias_q`,
# `bias_kstrided`) are fixed by whether and how the graph adds a bias or a sink, or drops
# attention probabilities. The
# tier bounds and capability flags (`n_max`, `head_dim_max`, `any_diagonal`,
# `kv_align`, `qk_mask`, `v_mask`) say which graphs an object can serve: the matcher gates on them, and
# autotune compares the objects they distinguish as separate catalog entries. For the
# SDPA backward, `has_dropout`, `padded`, `floor` and `dform` are fixed by the graph and the
# head-size ladder, and `store_db` and `gqa_pack` say which graphs an object serves (a
# dBias graph needs a dB-storing object; a packed-GQA object serves dense GQA only);
# `sink` selects the prep twin that writes the dSink term, and `bias_stage` is gated on
# the bias layout (an LDS-staged bias needs the 16-byte row contract). `bias_f32` (the bias
# is FLOAT beside 16-bit Q/K/V), `bias_stage_resolved` (how the object loads the bias:
# staged in LDS, directly where a staged row serves the graph too, or directly with no
# staged alternative) and `u2_role` (the value-head split: which of Hk == Hv or Hk != Hv
# graphs a row serves) say which graphs an object serves. The matchers keep
# reading all of them; the ones several kernels of an SDPA op share a graph on
# are also knobs of that op (ALTERNATIVE_KNOBS for the backward ops,
# FORWARD_ALTERNATIVE_KNOBS for the forward engines).
GRAPH_DETERMINED_FIELDS = {
    "N",
    "dtype",
    "scale_f32",
    "store_rstd",
    "n_max",
    "reduce_symbol",
    "head_dim",
    "head_dim_v",
    "head_dim_max",
    "qk_mask",
    "v_mask",
    "causal",
    "any_diagonal",
    "kv_align",
    "has_bias",
    "bias_f32",
    "bias_q",
    "bias_kstrided",
    "has_sink",
    "has_dropout",
    "merge_symbol",
    "fill_symbol",
    "kernel",
    "padded",
    "floor",
    "dform",
    "store_db",
    "gqa_pack",
    "sink",
    "bias_stage",
    "bias_stage_resolved",
    "u2_role",
    "grid",
    "gqa_ratio",
    "aligned_causal",
    "single_kv_tile",
    "carry_zero",
    "bwd_policy",
    "heads_q",
    "heads_kv",
    "keys",
    "width",
    "tiles",
    "producer_threads",
    "streamed_q",
    "direct_odd",
    "split_q",
    "split_kv",
}

# Fields that say when an object is preferred rather than how it was built: the
# score reads them, and like the graph-determined ones they are no knob for autotune,
# which benchmarks the objects themselves.
SELECTION_FIELDS = {"prefer_feature", "prefer_min", "prefer_max"}

# The schedule and launch geometry an object was built with, which never changes what
# it computes: the only fields an engine exposes as knobs. Every metadata field must be
# in exactly one of these three sets, so a new field cannot become a knob by default.
TUNING_FIELDS = {
    "block_threads",
    "block_m",
    "block_n",
    "row_subtiles",
    "dv_split",
    "hd_pair",
    "k_chunk",
    "waves_per_eu",
    "setprio",
    "kv_gpfetch",
    "k_prefetch_dist",
    "v_prefetch_dist",
    "kv_addr_hoist",
    "block_kv",
    "role_order",
    "hints",
    "num_waves",
    "mfma_rows",
    "dkv_shards",
    "block_q",
    "tight_registers",
    "num_stream_buffers",
    "vec_tail",
    "q_resident",
    "fp32_wmma",
    "wide_transport",
    "query_tiles",
}

# Graph-determined fields that are also knobs of one op, because kernels of that op with
# overlapping coverage differ in them. The matcher still reads each as a graph fact, so a
# dBias graph matches only dB-storing rows; the knob only addresses the alternatives among
# the rows that match. Per op and graph, the distinct values are:
#   padded      an exact tile and the padded tile of the same size serve a graph of that size
#               (merged: the tile-32 pair)
#   head_dim    the tile: a graph is served by its own tile and, for padded and `g1` rows, by
#               larger ones. It is the build tile (head_dim_v is not a function of it: a dQ
#               row carries the rung below its tile there)
#   floor       tail and `g1` rows of one tile
#   dform       a baked-dropout and a runtime-dropout row
#   gqa_pack    a packed and an unpacked dK/dV (and merged) row serve a grouped graph
#   store_db    a dB-storing and a dB-less dQ (and merged) row serve a bias graph without dBias
#   bias_stage  a staged and a direct bias row
# `tests/test_sdpa_bwd_enumeration.py` checks both directions over the shipped catalogue.
ALTERNATIVE_KNOBS: dict[str, frozenset[str]] = {
    "sdpa_bwd_prep": frozenset({"head_dim", "padded", "floor"}),
    "sdpa_bwd_dkdv": frozenset(
        {
            "head_dim",
            "padded",
            "floor",
            "dform",
            "gqa_pack",
            "bwd_policy",
            "split_q",
        }
    ),
    "sdpa_bwd_dq": frozenset(
        {
            "head_dim",
            "padded",
            "floor",
            "dform",
            "bias_stage",
            "store_db",
            "bwd_policy",
            "split_kv",
        }
    ),
    "sdpa_bwd_merged": frozenset({"padded", "gqa_pack", "store_db"}),
}

# Graph-determined fields that are also knobs of one SDPA forward engine, because the kernels of that
# engine that serve one graph differ in them. Same rule as ALTERNATIVE_KNOBS, kept apart because the
# backward enumeration tests parametrize over ALTERNATIVE_KNOBS and require backward-only keys.
# The forward engines' candidates are every kernel the graph and kernel matchers accept, and
# `tests/test_sdpa_fwd_enumeration.py` and the `Test<Engine>KnobTuples` census suites (one per engine
# below) check the sets. Per engine, the values the kernels serving one graph differ in are:
#   head_dim       the Q/K head dim an object is built for: a graph is served by its own tile and
#                  by a wider or generic one (on `sdpa_cdna`, gfx90a and gfx942 separate the
#                  Dv != D classes by it)
#   head_dim_v     (`sdpa_cdna`) the V head dim an object is built for (gfx950 separates the
#                  Dv != D classes by it)
#   head_dim_max   (`sdpa_aiw`, `sdpa_rdna`) the widest head dim a generic object serves: several
#                  generic tiers serve one graph
#   qk_mask        an object that masks Q/K columns beyond the head dim and an exact-width one
#   kv_align       a key-aligned and an any-key-length object
#   bias_kstrided  a vectorized and a key-strided bias object
#   any_diagonal   (dual-wave) an object for a zero diagonal offset and one for any offset
# Each set is the smallest that separates every pair of kernels serving one graph on every shipped
# arch. `sdpa_cdna_decode` has no entry: its tuning knobs already tell apart the candidates of every
# graph, which `TestFlydslSdpaCdnaDecodeKnobTuples` checks.
FORWARD_ALTERNATIVE_KNOBS: dict[str, frozenset[str]] = {
    "sdpa_cdna": frozenset(
        {"head_dim", "head_dim_v", "qk_mask", "kv_align", "bias_kstrided"}
    ),
    "sdpa_cdna_dualwave": frozenset({"any_diagonal", "qk_mask"}),
    "sdpa_aiw": frozenset({"head_dim", "head_dim_max", "bias_kstrided"}),
    "sdpa_rdna": frozenset({"head_dim", "head_dim_max"}),
    "sdpa_rdna_decode": frozenset({"head_dim"}),
    "sdpa_gfx1250": frozenset({"head_dim", "direct_odd"}),
    "sdpa_gfx1250_prefill": frozenset(
        {"aligned_causal", "single_kv_tile", "carry_zero"}
    ),
}


# Per op, the knobs an instance row may leave out, which the KMD reads at the value given here. The KMD of an op is one for every arch,
# so its schema holds these knobs whichever arch's rows are being described: prep's ``vec_tail`` is set only on the padded gfx942 and
# gfx90a rows, so the rows of every other arch (and the unset rows) do not carry it.
KMD_DEFAULTS: dict[str, dict[str, Any]] = {
    "sdpa_bwd_prep": {"vec_tail": -1},
    "sdpa_bwd_dkdv": {"bwd_policy": 0, "split_q": 0},
    "sdpa_bwd_dq": {"bwd_policy": 0, "split_kv": 0},
    "sdpa_bwd_decode": {"causal": 0},
    "sdpa_gfx1250": {"fp32_wmma": 0, "wide_transport": 0, "direct_odd": 0},
    "sdpa_gfx1250_prefill": {"aligned_causal": 0, "single_kv_tile": 0, "carry_zero": 0},
}


DECODE_ALTERNATIVE_KNOBS: dict[str, frozenset[str]] = {
    GFX1250_BWD_DECODE: frozenset({"width"}),
}


def alternative_knobs(op: str) -> frozenset[str]:
    """The graph-determined fields that @p op's engine exposes as knobs."""
    return (
        ALTERNATIVE_KNOBS.get(op, frozenset())
        | FORWARD_ALTERNATIVE_KNOBS.get(op, frozenset())
        | DECODE_ALTERNATIVE_KNOBS.get(op, frozenset())
    )


def knob_fields(op: str, fields: Any) -> list[str]:
    """The fields of @p fields that @p op's engine exposes as knobs, in schema order."""
    alternatives = alternative_knobs(op)
    return [f for f in fields if f in TUNING_FIELDS or f in alternatives]


# Legacy ops can declare a default engine estimate (RFC 0019 §3.1, predict_engine, L1).
# The slotted split engine's estimate is engine-level and models the whole program
# (RFC 0021). The estimate is the expected tflops of the engine's own pick, which engine
# selection reads before any catalog is enumerated. An engine without one is ordered by
# static rules whatever the graph, and FlyDSL's engines compete for graphs: on gfx1201
# sdpa_rdna, sdpa_rdna_decode and sdpa_aiw each match nearly every graph of the others'
# corpora.
#
# The estimate's `default` slot. No scorer is registered under its symbol, so the loader
# disables the estimate and keeps the engine (RFC 0019 §11.2), exactly as an engine with no
# estimate behaves; a trained model installed for an arch (below) is bound under that
# arch's key and takes precedence there.
ENGINE_ESTIMATE_METRIC = "tflops"

# Trained models live beside the op's descriptors where `uhd_gen promote` installs them,
# `heuristics/<ued-id>/<role>/<arch>/<metric>/` (a metric-less model directly under
# `<role>/<arch>/`), and the UED binds each under its role and arch key. The generator owns
# the UED, so it derives those bindings from what is installed: a regeneration keeps every
# trained model, and `--check` accepts a tree with models in it. A model under a gfx key
# wins over `default` on that arch (RFC 0020 §4.6), so the native ranker and the estimate
# slot stay the fallback everywhere else.
#
# `uhd_gen promote` is the reference for every binding: the roles it accepts, where it
# installs, and the form it writes (uhd_gen/promote.py `_rebind`). Every role binds a list per
# arch key, one UHD per ranking metric -- `predict_applicable_kernels`, the candidate
# generators for future JIT spaces, included. The IngestorGenerator emits the same form from
# its `engine.heuristics` config (#15101).
HEURISTICS_DIR = "heuristics"
_ROLES = ("sort_kernel_catalog", "predict_engine", "predict_applicable_kernels")
_ARCH_KEY = re.compile(r"default|gfx[0-9a-f]+")


def installed_models(
    op_dir: Path, ued_id: str
) -> dict[str, dict[str, list[tuple[str | None, str]]]]:
    """Role -> arch key -> [(metric or None, UHD id)] of the trained models installed for an op.

    Refuses a model filed anywhere but its own engine's, role's, arch's and (if it has one)
    metric's folder, one trained against another engine, and two models one key would bind
    for the same metric -- the loader would disable that metric there (RFC 0019 §3.1).
    """
    root = op_dir / HEURISTICS_DIR
    installed: dict[str, dict[str, list[tuple[str | None, str]]]] = {}
    for path in sorted(root.rglob("*.uhd.json")) if root.is_dir() else []:
        parts = path.relative_to(root).parts
        if len(parts) in (4, 5) and parts[0] != ued_id and _is_uuid(parts[0]):
            raise HkpPackError(
                f"{path}: filed under engine id {parts[0]}, but this engine's id is now "
                f"{ued_id}: the id fingerprints the op's KMD fields (ued_id), so a field "
                "change moved it. Retrain the model, or move it under the new id with its "
                "trained_against UED id and selector revision updated"
            )
        if len(parts) not in (4, 5) or parts[0] != ued_id:
            raise HkpPackError(
                f"{path}: a trained model is installed at "
                f"{HEURISTICS_DIR}/{ued_id}/<role>/<arch>/[<metric>/]"
            )
        role, arch = parts[1], parts[2]
        folder_metric = parts[3] if len(parts) == 5 else None
        if role not in _ROLES or not _ARCH_KEY.fullmatch(arch):
            raise HkpPackError(
                f"{path}: '{role}/{arch}' is not a role and arch key uhd_gen promote "
                f"binds ({', '.join(_ROLES)}; default or gfx<id>)"
            )
        doc = json.loads(path.read_text(encoding="utf-8"))
        metric = (doc.get("score") or {}).get("metric")
        if metric != folder_metric:
            raise HkpPackError(
                f"{path}: filed under metric {folder_metric!r} but its score.metric is "
                f"{metric!r}; promote files a model under its metric, a metric-less one "
                "directly under the arch"
            )
        trained = ((doc.get("trained_against") or {}).get("ued") or {}).get("id")
        if trained != ued_id:
            raise HkpPackError(
                f"{path}: trained against UED {trained!r}, not this engine's {ued_id}"
            )
        models = installed.setdefault(role, {}).setdefault(arch, [])
        if any(existing == metric for existing, _ in models):
            raise HkpPackError(
                f"{path}: a second {metric or '(metric-less)'} model for {role}/{arch}; "
                "the loader would disable that metric on that key"
            )
        models.append((metric, doc["id"]))
    return installed


RoleMaps = dict[str, dict[str, list[tuple[str | None, str]]]]


def bind_installed(roles: RoleMaps, installed: RoleMaps) -> None:
    """Bind every installed model into @p roles, in place of the slot of its metric."""
    for role, by_arch in installed.items():
        for arch, models in by_arch.items():
            slot = roles.setdefault(role, {}).setdefault(arch, [])
            for metric, model_id in models:
                # A trained model takes its metric's place, as promote's rebinding does.
                slot[:] = [entry for entry in slot if entry[0] != metric]
                slot.append((metric, model_id))


def role_maps(
    roles: RoleMaps, installed: RoleMaps
) -> dict[str, dict[str, str | list[str]]]:
    """The UED form of @p roles, each value as `uhd_gen promote` writes it.

    Promoting into the UED and regenerating then bind the same values (promote appends a new
    arch key; this sorts, `default` first): a key a trained model is bound under is a list (one
    UHD per metric), as promote's rebinding leaves it; a key only the generator fills (the
    native ranker, the estimate's slot) stays the bare id it writes.
    """
    trained = {
        model
        for by_arch in installed.values()
        for models in by_arch.values()
        for _, model in models
    }

    def bound(ids: list[tuple[str | None, str]]) -> str | list[str]:
        models = [model for _, model in ids]
        if trained.intersection(models):
            return models
        return models[0] if len(models) == 1 else models

    return {
        role: {
            arch: bound(ids)
            for arch, ids in sorted(
                by_arch.items(), key=lambda item: (item[0] != "default", item[0])
            )
        }
        for role, by_arch in roles.items()
    }


def estimate_document(uhd_id: str, name: str, symbol: str) -> dict[str, Any]:
    """The engine estimate's `default` slot: a native UHD no scorer is registered under."""
    return {
        "version": DESCRIPTOR_VERSION,
        "id": uhd_id,
        "name": f"flydsl {name} engine estimate",
        "provenance": (
            "Default slot for the engine estimate: a trained model installed "
            "under heuristics/ for an arch takes precedence there. No scorer is "
            "registered under this symbol, so on any other arch the loader "
            "disables the estimate and keeps the engine."
        ),
        "adapter": "native",
        "objective": "max",
        "score": {"metric": ENGINE_ESTIMATE_METRIC},
        "native": {"symbol": symbol},
    }


def _is_uuid(text: str) -> bool:
    try:
        uuid.UUID(text)
    except ValueError:
        return False
    return True


# uuid5 from a name, so ids are stable across regenerations and adding a
# thirteenth instance cannot disturb the twelve already shipped. The namespace
# is itself derived from a URL rather than being a magic constant. The engine's
# (UED) id also carries a fingerprint of its kernel fields (`ued_id`), so it moves
# exactly when they do; every other id is the op's name alone.
_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL,
    "https://github.com/ROCm/rocm-libraries/dnn-providers/hip-kernel-provider/flydsl",
)


def _uuid(name: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, name))


def kmd_fields(op: str, fields: dict[str, str]) -> list[dict[str, Any]]:
    """The KMD's field records for an op's knobs, in the order its instances declare them."""
    records = []
    for name, type_token in fields.items():
        record: dict[str, Any] = {"name": name, "type": type_token}
        # Only the tunable field and the knobs of ``KMD_DEFAULTS`` carry a default. The rest are required:
        # `coerceKernelMetadata` (DescriptorLoader.hpp:1291) drops the whole
        # pack when a field with no default is missing, which is the loud
        # failure we want if an instance ever ships without its dtype or N.
        if name == "block_threads":
            record["default_value"] = 256
        elif name in KMD_DEFAULTS.get(op, {}):
            record["default_value"] = KMD_DEFAULTS[op][name]
        records.append(record)
    return records


# These gfx1250 UEDs originally used name-only IDs. Keep those IDs only while
# their metadata fields still match the schema that qualified them.
_LEGACY_CONCRETE_SCHEMAS = {
    "sdpa_bwd_decode": "1889a3aebf0fb123",
    "sdpa_gfx1250": "75cb339d7283bce6",
    "sdpa_gfx1250_prefill": "cf62dd84e8b61900",
}


def ued_id(op: str, fields: dict[str, str]) -> str:
    """The engine's id: its op name and a fingerprint of its KMD's field records.

    Measurements are filed by engine id, and a model is trained against one field list
    (the UHD pipeline keys each engine's datasets by this id and refuses a collection
    whose fields differ from the ones its dataset holds). So an engine whose kernel
    fields change gets a new id, and with it new datasets and a new selector revision,
    rather than mixing measurements that disagree on what a kernel's fields are.
    Unchanged fields keep the id, and with it every model trained against the engine.
    """
    fingerprint = _fingerprint(kmd_fields(op, fields))
    if _LEGACY_CONCRETE_SCHEMAS.get(op) == fingerprint:
        return _uuid(f"ued/{op}")
    return _uuid(f"ued/{op}/fields-{fingerprint}")


def split_ued_id(slot_fields: dict[str, dict[str, str]]) -> str:
    """The split engine's id: ``ued_id``'s rule over every slot's KMD field records.

    Its slots share one UED, so the id fingerprints each slot's fields in slot (launch)
    order and moves when any slot's fields change.
    """
    records = [
        {
            "slot": slot_of(op),
            "fields": [
                field
                for field in kmd_fields(op, slot_fields[op])
                if field["name"] != BWD_POLICY_FIELD
            ],
        }
        for op in SPLIT_SLOT_OPS
    ]
    return _uuid(f"ued/{SPLIT_ENGINE}/fields-{_fingerprint(records)}")


def _fingerprint(records: list[dict[str, Any]]) -> str:
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class KernelEntry(NamedTuple):
    """One checked-in code object and its manifest record."""

    op: str
    path: Path
    data: bytes
    record: dict[str, Any]
    # The companion objects the row launches beside its own, by role (``REDUCE_ROLE``, ``TAILZERO_ROLE``, ``DVONLY_ROLE``): the
    # manifest ``companions`` entries of the row (the reduce of its bias dtype, the tail-zero of its dtype, which is the V-head object
    # for a ``u2=dq`` row; the dV-only ``instances`` record of a ``u2=dk`` row) plus the path of each object. None for a row with none.
    companions: dict[str, dict[str, Any]] | None = None


GFX1250_HELPER_OPS = frozenset({"sdpa_head_pad", "sdpa_dropout_mask"})
GFX1250_OPS = frozenset(
    {
        "sdpa_gfx1250",
        "sdpa_gfx1250_prefill",
    }
)
GFX1250_BWD_OPS = frozenset(SPLIT_SLOT_OPS)


def is_gfx1250_helper(op: str, arch: str) -> bool:
    return arch == "gfx1250" and op in GFX1250_HELPER_OPS


def is_gfx1250_decode(op: str, arch: str) -> bool:
    return arch == "gfx1250" and op == "sdpa_rdna_decode"


def is_gfx1250_bwd(op: str, arch: str) -> bool:
    return arch == "gfx1250" and op in GFX1250_BWD_OPS


def validate_gfx1250_bwd_slots(ops: set[str], where: str) -> None:
    present = ops & GFX1250_BWD_OPS
    if present and present != GFX1250_BWD_OPS:
        missing = sorted(GFX1250_BWD_OPS - present)
        raise ValueError(f"{where}: incomplete gfx1250 split slots: missing {missing}")


def validate_toolchain(op: str, arch: str, toolchain: dict, where: str) -> None:
    """A manifest cannot borrow another compiler cohort's provenance."""
    from generators import _flydsl_env, _gfx1250_env

    backward = is_gfx1250_bwd(op, arch)
    backward_decode = arch == "gfx1250" and op == GFX1250_BWD_DECODE
    concrete = (
        backward
        or op in GFX1250_OPS
        or is_gfx1250_helper(op, arch)
        or is_gfx1250_decode(op, arch)
        or backward_decode
    )
    expected = _gfx1250_env if concrete else _flydsl_env
    if toolchain.get("flydsl_version") != expected.FLYDSL_VERSION:
        raise ValueError(
            f"{where}: {op} requires FlyDSL {expected.FLYDSL_VERSION}, "
            f"manifest records {toolchain.get('flydsl_version')!r}"
        )
    if not concrete:
        return
    if arch != _gfx1250_env.TARGET or toolchain.get("compile_target") != arch:
        raise ValueError(
            f"{where}: the gfx1250 compiler cohort requires concrete gfx1250"
        )
    forward_source_pins = (
        ()
        if backward or backward_decode
        else (
            ("aiter_kernels_commit", _gfx1250_env.AITER_KERNELS_COMMIT),
            ("rdna_source_commit", _gfx1250_env.RDNA_SOURCE_COMMIT),
        )
    )
    for key, value in forward_source_pins:
        if toolchain.get(key) != value:
            raise ValueError(
                f"{where}: {key} does not identify the pinned vendored sources"
            )
    version = toolchain.get("rocm_version")
    if (
        not isinstance(version, str)
        or not version.strip()
        or version.strip().lower() == "unknown"
    ):
        raise ValueError(f"{where}: gfx1250 requires recorded ROCm SDK provenance")
    metadata_digest = toolchain.get("flydsl_distribution_metadata_sha256", "")
    if (
        not isinstance(metadata_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", metadata_digest) is None
    ):
        raise ValueError(
            f"{where}: gfx1250 requires the installed compiler metadata SHA256"
        )
    inputs_hash = toolchain.get("flydsl_distribution_inputs_sha256", "")
    if (
        not isinstance(inputs_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", inputs_hash) is None
    ):
        raise ValueError(
            f"{where}: gfx1250 requires wheel-verified compiler input SHA256"
        )


def validate_gfx1250_catalog(manifest: dict, where: str) -> None:
    """An input digest is not proof that every promised row was materialized."""
    from generators._instances import instances_for

    op = manifest["op"]
    arch = manifest["arch"]
    backward = is_gfx1250_bwd(op, arch)
    if is_gfx1250_decode(op, arch):
        from generators import gen_sdpa_rdna_decode_gfx1250 as decode

        rows = decode.instances()
    elif (
        op in GFX1250_OPS
        or is_gfx1250_helper(op, arch)
        or backward
        or op == GFX1250_BWD_DECODE
    ):
        rows = instances_for(op, arch)
    else:
        return
    expected = [row.to_record() for row in rows]
    actual = [
        {
            key: record.get(key)
            for key in ("name", "op", "dtype", "priority", "tier", "knobs")
        }
        for record in manifest.get("instances", [])
    ]
    if actual != expected:
        raise ValueError(
            f"{where}: gfx1250 manifest rows do not match the complete ordered instance catalog"
        )
    if backward:
        from generators import gen_sdpa_gfx1250_bwd as bwd

        kind = op.removeprefix("sdpa_bwd_")
        if kind in ("dkdv", "dq"):
            pins = manifest.get("toolchain", {}).get("device_codegen", {})
            if (
                not isinstance(pins, dict)
                or pins.get("revision") != bwd.DEVICE_CODEGEN_REVISION
                or not isinstance(pins.get("inputs_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", pins["inputs_sha256"]) is None
            ):
                raise ValueError(
                    f"{where}: missing pinned backward device compiler inputs"
                )
            for record in manifest["instances"]:
                revision = (
                    bwd.DEVICE_CODEGEN_REVISION
                    if bwd.uses_pinned_codegen(kind, record["knobs"])
                    else None
                )
                if record.get("device_codegen") != revision:
                    raise ValueError(
                        f"{where}: unexpected device compiler for {record['name']}"
                    )

        specs = [r.get("schedule_spec") for r in manifest["instances"]]
        if specs != [spec.key() for _, spec in bwd._rows(op)]:
            raise ValueError(
                f"{where}: gfx1250 backward compile schedules disagree with the catalog"
            )
        companions = tuple(r.get("spec") for r in manifest.get("companions", []))
        if companions != bwd.companion_specs(op):
            raise ValueError(
                f"{where}: expected exactly the catalog's gfx1250 backward companions"
            )


def validate_gfx1250_record(op: str, record: dict, described: dict, where: str) -> None:
    """Check ordered semantic ABI and native launch metadata against the real ELF."""
    from generators import (
        gen_sdpa_dropout_mask,
        gen_sdpa_gfx1250,
        gen_sdpa_gfx1250_prefill,
        gen_sdpa_head_pad,
    )
    from generators._codeobject import arg_records

    module = {
        "sdpa_gfx1250": gen_sdpa_gfx1250,
        "sdpa_gfx1250_prefill": gen_sdpa_gfx1250_prefill,
        "sdpa_head_pad": gen_sdpa_head_pad,
        "sdpa_dropout_mask": gen_sdpa_dropout_mask,
    }[op]
    signature = module._EXPECTED_SIGNATURE
    segment = module._KERNARG_SEGMENT_SIZE
    names = module._SEMANTIC_ARG_NAMES
    if (
        described["signature"] != signature
        or described["kernarg_segment_size"] != segment
    ):
        raise ValueError(
            f"{where}: gfx1250 ELF kernarg layout disagrees with the native ABI"
        )
    if (
        record.get("args") != arg_records(names, signature)
        or record.get("kernarg_segment_size") != segment
    ):
        raise ValueError(
            f"{where}: gfx1250 manifest argument names/order/layout disagree with the native ABI"
        )
    threads = (
        gen_sdpa_gfx1250._prefill_block_threads(record["knobs"])
        if op == "sdpa_gfx1250"
        else record["knobs"]["block_threads"]
    )
    if (
        record.get("block") != [threads, 1, 1]
        or record.get("grid_rule") != module._GRID_RULE
    ):
        raise ValueError(
            f"{where}: gfx1250 launch geometry disagrees with the native dispatcher"
        )


def collect(content_dir: Path, arch: str) -> list[KernelEntry]:
    """Every object the manifests under ``<content>/*/<arch>/`` name.

    Raises on a manifest that disagrees with its own location, on a named object
    that is absent, on one whose bytes do not hash to the recorded SHA256, and on
    one built for a processor other than the one its directory names.
    """
    # The objects of a companion-only op (``COMPANION_ONLY_OPS``) are read first: the rows that launch them are in other manifests.
    manifests = sorted(
        content_dir.glob(f"*/{arch}/{MANIFEST_NAME}"),
        key=lambda path: (path.parent.parent.name not in COMPANION_ONLY_OPS, path),
    )
    if not manifests:
        raise FileNotFoundError(
            f"no */{arch}/{MANIFEST_NAME} under {content_dir}; run the generators "
            "for this arch first (see flydsl/REGEN.md)"
        )

    if arch == "gfx1250":
        validate_gfx1250_bwd_slots(
            {path.parent.parent.name for path in manifests}, str(content_dir)
        )
    entries: list[KernelEntry] = []
    companion_only: dict[tuple[str, str], dict[str, Any]] = {}
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        op = manifest["op"]
        # The manifest records the arch it was built for and the op it holds; the
        # directory claims both. A disagreement means an object is about to be
        # described for hardware it was not compiled for.
        if manifest.get("arch") != arch or manifest_path.parent.name != arch:
            raise ValueError(
                f"{manifest_path}: manifest records arch '{manifest.get('arch')}' "
                f"but sits under '{manifest_path.parent.name}/'"
            )
        if manifest_path.parent.parent.name != op:
            raise ValueError(
                f"{manifest_path}: manifest records op '{op}' but sits in "
                f"'{manifest_path.parent.parent.name}/'"
            )
        validate_toolchain(op, arch, manifest.get("toolchain", {}), str(manifest_path))
        validate_gfx1250_catalog(manifest, str(manifest_path))
        # The objects must be built from the sources in this tree. A kernel or
        # generator edit without a regeneration would otherwise ship objects that
        # no longer match what a reviewer reads.
        recorded = manifest.get("toolchain", {}).get("inputs_sha256")
        backward = is_gfx1250_bwd(op, arch)
        if backward:
            from generators import gen_sdpa_gfx1250_bwd as bwd

            current = bwd.cohort_digest(op)
        elif is_gfx1250_decode(op, arch):
            from generators import gen_sdpa_rdna_decode_gfx1250 as decode

            current = decode.cohort_digest()
        else:
            current = inputs_digest(op, arch)
        if recorded != current:
            raise ValueError(
                f"{manifest_path}: the objects were generated from kernel and "
                f"generator sources with digest {recorded}, but the tree's are "
                f"{current}. Regenerate ({op}, {arch}) as flydsl/REGEN.md describes."
            )
        # An object the manifest no longer names is left behind when an instance is
        # renamed or dropped; the generators write objects but never delete them.
        companions = manifest.get("companions", [])
        named = {record["file"] for record in manifest["instances"]}
        if op == GFX1250_BWD_DECODE:
            named |= {record["merge"]["file"] for record in manifest["instances"]}
        named |= {companion["file"] for companion in companions}
        stray = sorted(
            p.name for p in manifest_path.parent.glob("*.hsaco") if p.name not in named
        )
        if stray:
            raise ValueError(
                f"{manifest_path.parent}: {len(stray)} object(s) the manifest does not "
                f"name, e.g. '{stray[0]}'. Delete them: they are left over from a "
                "previous generation and would ship unreferenced."
            )
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for companion in companions:
            path = manifest_path.parent / companion["file"]
            if not path.is_file():
                raise FileNotFoundError(
                    f"{manifest_path} names companion '{companion['file']}' but {path} does not exist"
                )
            data = path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual != companion["sha256"]:
                raise ValueError(
                    f"{path}: SHA256 {actual} does not match the {companion['sha256']} "
                    f"recorded in {manifest_path}. Regenerate the object rather than "
                    "editing the manifest."
                )
            where = str(path)
            described = describe(data, where, companion["symbol"])
            verify_arch(described, arch, where)
            if backward:
                bwd.verify_record(
                    companion_identity(companion)[0], companion, data, described, where
                )
            verify_generic(data, arch, where)
            key = companion_identity(companion)
            if key in by_key:
                raise ValueError(
                    f"{manifest_path}: two companions for role {key[0]}, dtype {key[1]}"
                )
            by_key[key] = {**companion, "path": path}
        for record in manifest["instances"]:
            path = manifest_path.parent / record["file"]
            if not path.is_file():
                raise FileNotFoundError(
                    f"{manifest_path} names '{record['file']}' but {path} does not exist"
                )
            data = path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual != record["sha256"]:
                raise ValueError(
                    f"{path}: SHA256 {actual} does not match the {record['sha256']} "
                    f"recorded in {manifest_path}. Regenerate the object rather than "
                    "editing the manifest."
                )
            # The directory is the claim the descriptors turn into `arch`; the
            # object's own target is the fact. The packer compares neither.
            where = str(path)
            described = describe(data, where, record["symbol"])
            verify_arch(described, arch, where)
            if op in GFX1250_OPS or is_gfx1250_helper(op, arch):
                validate_gfx1250_record(op, record, described, where)
                verify_target(data, described, where)
                launch = verify_launch(
                    data, described["symbol"], record["block"][0], where
                )
                if any(record.get(key) != value for key, value in launch.items()):
                    raise ValueError(
                        f"{where}: manifest wave/workgroup facts disagree with ELF"
                    )
            if is_gfx1250_decode(op, arch):
                fields = decode.abi_fields(
                    data,
                    record["knobs"]["merge_symbol"],
                    where,
                    head_dim=record["knobs"]["head_dim"],
                )
                if any(record.get(key) != value for key, value in fields.items()):
                    raise ValueError(
                        f"{where}: gfx1250 decode manifest disagrees with ELF"
                    )
            if backward:
                bwd.verify_record(
                    op.removeprefix("sdpa_bwd_"), record, data, described, where
                )
            verify_generic(data, arch, where)
            if op in COMPANION_ONLY_OPS:
                # Named from a sibling op's folder, as the merged rows name the dQ tail-zero objects.
                key = companion_identity(record)
                if key in companion_only:
                    raise ValueError(f"{manifest_path}: two objects for {key}")
                companion_only[key] = {
                    **record,
                    "file": f"../../{op}/{arch}/{record['file']}",
                    "path": path,
                }
                continue
            knobs = record["knobs"]
            # A value-head split object defines the kernel of its own (the dV-only object that of the dK-only one).
            u2 = knobs.get("u2")
            if u2 in ("dk", "dv", "dq"):
                kind = "dq" if u2 == "dq" else "dkdv"
                want = bwd.U2_SYMBOLS[kind] if backward else U2_SYMBOLS[arch, kind]
                if record["symbol"] != want:
                    raise ValueError(
                        f"{path}: a u2={u2} row of {arch} defines {record['symbol']!r}, not {want!r}"
                    )
            # The dB reduce of a row is keyed by its bias dtype (FLOAT for a ``bias_f32`` row beside 16-bit Q); the tail-zero by its
            # dtype, the V-head object for a row of the value-head split.
            bias_dtype = "fp32" if knobs.get("bias_f32") == 1 else record["dtype"]
            tailzero_role = (
                TAILZERO_HV_ROLE if knobs.get("u2") == "dq" else TAILZERO_ROLE
            )
            row_companions = {
                role: by_key[source_role, dtype]
                for role, source_role, dtype in (
                    (REDUCE_ROLE, REDUCE_ROLE, bias_dtype),
                    (TAILZERO_ROLE, tailzero_role, record["dtype"]),
                )
                if (source_role, dtype) in by_key
            }
            if op == GFX1250_BWD_DECODE:
                from generators.gen_sdpa_bwd_decode import verify_object

                width = knobs["width"]
                pointers = 11 if width in (59, 111) or width < 0 else 9

                verify_object(
                    data,
                    record["symbol"],
                    knobs["producer_threads"],
                    pointers,
                    2 if width < 0 else 1,
                    where,
                )
                merge = record["merge"]
                merge_path = manifest_path.parent / merge["file"]
                merge_data = merge_path.read_bytes()
                if hashlib.sha256(merge_data).hexdigest() != merge["sha256"]:
                    raise ValueError(
                        f"{merge_path}: decode merge SHA256 disagrees with manifest"
                    )
                verify_object(
                    merge_data, merge["symbol"], 128, 2, int(width < 0), str(merge_path)
                )
                row_companions["merge"] = {**merge, "path": merge_path}
            split_policy = knobs.get("bwd_policy")
            if op == "sdpa_bwd_dkdv" and split_policy in (2, 6, 7, 9):
                count = {2: 2, 6: 3, 7: 4, 9: 2}[split_policy]
                merge = by_key.get((f"c{count}_merge", record["dtype"]))
                if merge is None or not backward:
                    raise HkpPackError(
                        f"{path}: missing concrete C{count} merge object"
                    )
                row_companions["merge"] = merge
            role = (
                GFX1250_BWD_FP16_D256_MQA_MERGES.get(split_policy)
                or GFX1250_BWD_D64_MQA_MERGES.get(split_policy)
                or GFX1250_BWD_FP32_HEAD_MERGES.get(split_policy)
                or ("c2_runtime_bf16_merge" if split_policy == 64 else None)
                or ("c2_runtime_f16_merge" if split_policy == 65 else None)
            )
            if op == "sdpa_bwd_dkdv" and role is not None:
                merge = by_key.get((role, record["dtype"]))
                if merge is None or not backward:
                    raise HkpPackError(f"{path}: missing concrete {role} object")
                row_companions["merge"] = merge
            # A dQ or merged row that stores dB through a reduce names its symbol; the reduce is a standalone companion object (gfx11) or a
            # second kernel of the row's own object (gfx950; a gfx942/gfx90a ``ship: combined`` fp32 row, beside 16-bit rows whose reduce is
            # a standalone companion), launched through ``sources`` either way. A row with no ``reduce_symbol`` launches none.
            reduce = row_companions.pop(REDUCE_ROLE, None)
            combined = record.get("ship") == "combined"
            if combined:
                reduce = None
            reduce_symbol = knobs.get("reduce_symbol") if op in MAIN_LAUNCH else None
            standalone = not combined and any(role == REDUCE_ROLE for role, _ in by_key)
            if reduce_symbol:
                if reduce is None and standalone:
                    raise ValueError(
                        f"{path}: names reduce symbol {reduce_symbol!r}, "
                        f"the manifest has no {bias_dtype} {REDUCE_ROLE} companion"
                    )
                if reduce is None:
                    reduce = {
                        "file": record["file"],
                        "symbol": reduce_symbol,
                        "path": path,
                    }
                elif reduce["symbol"] != reduce_symbol:
                    raise ValueError(
                        f"{path}: names reduce symbol {reduce_symbol!r}, "
                        f"the {bias_dtype} companion is {reduce['symbol']!r}"
                    )
                row_companions[REDUCE_ROLE] = reduce
            if op == "sdpa_bwd_prep" and knobs.get("sink") == 1:
                # The sink twin writes the per-row sink terms; the dSink reduce of its dtype folds them into dSink.
                dsink = companion_only.get((DSINK_REDUCE_ROLE, record["dtype"]))
                if dsink is None:
                    raise ValueError(
                        f"{path}: a sink-twin prep row launches the {DSINK_REDUCE_ROLE} object of dtype {record['dtype']}, "
                        f"but no {COMPANION_ONLY_OPS[0]}/{arch} manifest has one; generate it first, into the same content root"
                    )
                row_companions[DSINK_REDUCE_ROLE] = dsink
            if (op == "sdpa_bwd_dkdv" and knobs.get("split_q") == 1) or (
                op == "sdpa_bwd_dq" and knobs.get("split_kv") == 1
            ):
                split_reduce = by_key.get((SPLIT_REDUCE_ROLE, record["dtype"]))
                if split_reduce is None:
                    raise ValueError(
                        f"{path}: {op} split row requires {SPLIT_REDUCE_ROLE} companion for dtype {record['dtype']}"
                    )
                row_companions[SPLIT_REDUCE_ROLE] = split_reduce
            if op in MAIN_LAUNCH and TAILZERO_ROLE not in row_companions:
                raise ValueError(
                    f"{path}: {op} rows launch the {tailzero_role} companion, but {manifest_path} has none "
                    f"for dtype {record['dtype']}"
                )
            entries.append(KernelEntry(op, path, data, record, row_companions or None))
    return attach_dvonly(entries)


def _spec_key(entry: KernelEntry) -> str:
    field = (
        "schedule_spec" if is_gfx1250_bwd(entry.op, entry.path.parent.name) else "spec"
    )
    return entry.record[field]


def parse_backward_schedule(key: str, *, concrete: bool):
    if concrete:
        from generators.gen_sdpa_gfx1250_bwd import Schedule

        return Schedule.parse(key)
    return Spec.parse(key)


def _parsed_schedule(entry: KernelEntry, key: str):
    return parse_backward_schedule(
        key, concrete=is_gfx1250_bwd(entry.op, entry.path.parent.name)
    )


def attach_dvonly(entries: list[KernelEntry]) -> list[KernelEntry]:
    """@p entries with each dV-only dK/dV row (``u2=dv``) attached to its dK-only row (``u2=dk``) and no longer an entry of its own.

    A dV-only object is no KMD kernel: it is the second launch of the dK-only row whose Spec is equal to its own apart from ``u2``
    (``DVONLY_ROLE`` of that row's ``companions``). The two are launched over one workgroup shape, so a pair whose ``block_threads`` or
    ``block_kv`` differ is refused, as is a dK-only row without a partner and a dV-only row without one.
    """

    def role(entry: KernelEntry) -> str:
        """The ``u2`` knob of a dK/dV row as the manifest spells it (``auto``: none)."""
        return (
            entry.record["knobs"].get("u2", "auto")
            if entry.op == "sdpa_bwd_dkdv"
            else "auto"
        )

    dv_rows: dict[str, KernelEntry] = {}
    for entry in entries:
        if role(entry) == "dv":
            spec = _parsed_schedule(entry, _spec_key(entry))
            dv_rows[replace(spec, u2="dk").key()] = entry
    kept: list[KernelEntry] = []
    paired: set[str] = set()
    for entry in entries:
        if role(entry) == "auto":
            kept.append(entry)
        elif role(entry) == "dk":
            spec = _parsed_schedule(entry, _spec_key(entry)).key()
            partner = dv_rows.get(spec)
            if partner is None:
                raise ValueError(
                    f"{entry.record['name']}: a dK-only row (u2=dk) has no dV-only row (u2=dv) equal to it apart from u2"
                )
            for field in ("block_threads", "block_kv"):
                if entry.record["knobs"].get(field) != partner.record["knobs"].get(
                    field
                ):
                    raise ValueError(
                        f"{entry.record['name']} and {partner.record['name']}: the dK-only and dV-only rows launch over one "
                        f"workgroup shape, but {field} is {entry.record['knobs'].get(field)} and "
                        f"{partner.record['knobs'].get(field)}"
                    )
            paired.add(spec)
            kept.append(
                entry._replace(
                    companions={
                        **(entry.companions or {}),
                        DVONLY_ROLE: {
                            "spec": _spec_key(partner),
                            "file": partner.record["file"],
                            "symbol": partner.record["symbol"],
                            "sha256": partner.record["sha256"],
                            "path": partner.path,
                        },
                    }
                )
            )
    unpaired = sorted(set(dv_rows) - paired)
    if unpaired:
        raise ValueError(
            f"{len(unpaired)} dV-only row(s) (u2=dv) have no dK-only row (u2=dk) equal to them apart from u2, e.g. "
            f"{dv_rows[unpaired[0]].record['name']}"
        )
    return kept


def _metadata_type(value: Any) -> str:
    """The KMD type token for a manifest knob value.

    A null knob means "not baked" and is carried as the `GENERIC_N` int
    sentinel, so it types as an int like its baked siblings -- one field cannot
    change type between instances.
    """
    if value is None or isinstance(value, int) and not isinstance(value, bool):
        return "int"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    raise HkpPackError(f"knob value {value!r} has no metadata type")


def _metadata_value(key: str, value: Any) -> Any:
    if value is None:
        if key not in SHAPE_KNOBS:
            raise HkpPackError(
                f"knob '{key}' is null but is not a shape knob; only a shape "
                "knob has a 'not baked' sentinel"
            )
        return GENERIC_N
    return value


def rne_pin_problem(spec: Spec) -> str | None:
    """Why @p spec may not ship, or None: a bf16 dK/dV or dQ pin of an arch with the ``rne`` knob must spell ``rne=1``.

    Without it the kernel narrows P and dS to bf16 by truncation, which biases the gradients; the shipped rows
    round to nearest even. This is a shipping rule, not a Spec rule: a sweep may build and measure ``rne=0``
    objects, but none may be installed (``tools/sdpa_bwd_tables_from_sweep.py``) or described here.

    The rule covers every arch whose knob list (``knobs_of``) has ``rne``: today the generic gfx11 and gfx12 targets.
    There it also covers the dB output: a dQ row with a bias stores its dS packs as dB, so a truncated dS is a
    truncated user-visible dB. gfx950 has no ``rne`` knob and is exempt: its bf16 narrowing is the hardware's
    round-to-nearest-even conversion (``v_cvt_pk_bf16_f32``), the same for every row.
    """
    if spec.kernel not in ("dkdv", "dq", "merged") or spec.dtype != "bf16":
        return None
    if spec.rne == 1 or (
        spec.arch != "gfx1250"
        and "rne" not in knobs_of(spec.kernel, spec.arch, spec.dtype)
    ):
        return None
    return (
        f"{spec.key()}: a bf16 {spec.kernel} row of {spec.arch} must spell rne=1 "
        "(without it P and dS are truncated, not rounded)"
    )


def _spec_keys(entry: KernelEntry) -> list[str]:
    """The Spec keys of the objects of @p entry: its own and, for a dK-only row, its dV-only partner's."""
    dvonly = (entry.companions or {}).get(DVONLY_ROLE)
    return [_spec_key(entry), *([dvonly["spec"]] if dvonly else [])]


def require_rne_pins(entries: list[KernelEntry]) -> None:
    """Raise ValueError naming every shipped SDPA backward dK/dV or dQ row that ``rne_pin_problem`` refuses (a dV-only partner included)."""
    problems = [
        f"{entry.path.name}: {problem}"
        for entry in entries
        if entry.op in ("sdpa_bwd_dkdv", "sdpa_bwd_dq", "sdpa_bwd_merged")
        for key in _spec_keys(entry)
        if (problem := rne_pin_problem(_parsed_schedule(entry, key))) is not None
    ]
    if problems:
        shown = "; ".join(problems[:3]) + (", ..." if len(problems) > 3 else "")
        raise ValueError(f"{len(problems)} shipped row(s) break the rne rule: {shown}")


class OpDescriptors:
    """The one-per-op descriptors: schema, engine, heuristic, dispatch, matcher.

    A slot op of the split engine owns only the slot's share: its KMD, dispatch and
    kernel matcher, on the engine's symbols, ids and shared UED (``SplitEngine``).

    Shared by every arch's pack of the op and authored once, under ``<op>/``.
    The packer copies them into each shard whose pack reaches them, so the ids
    are deliberately *not* arch-scoped: two shards carrying the same engine with
    the same id and the same bytes is how the catalog settles them into one
    entry rather than two rival engines.
    """

    def __init__(
        self,
        op: str,
        fields: dict[str, str],
        installed: dict[str, dict[str, list[tuple[str | None, str]]]] | None = None,
        ued: str | None = None,
    ) -> None:
        self.op = op
        self.slot = slot_of(op)
        self.stem = f"flydsl_{op}"
        self.fields = fields
        if op not in SPLIT_SLOT_OPS:
            self.symbols = f"hipkernel.flydsl_{op}"
            engine = op
        else:
            engine = SPLIT_ENGINE
            self.symbols = f"hipkernel.flydsl_{engine}.{self.slot}"
        self.installed = installed or {}

        self.kmd_id = self.descriptor_id("kmd")
        self.uhd_id = self.descriptor_id("uhd")
        self.udd_id = self.descriptor_id("udd")
        # The dispatches of the op's extra packs (``EXTRA_PACKS``): dispatch suffix -> file stem.
        self.extra_packs = dict(EXTRA_PACKS.get(op, {}))
        if ued is None:
            if self.slot is not None:
                raise ValueError(
                    f"{op}: a slot op shares the split engine's UED id; pass it"
                )
            ued = ued_id(op, fields)
        self.ued_id = ued
        self.umd_id = self.descriptor_id("umd", "/kernel")
        self.estimate_uhd_id = self.descriptor_id("uhd", "/predict_engine")

    def descriptor_id(self, kind: str, suffix: str = "") -> str:
        return _uuid(f"{kind}/{self.op}{suffix}")

    def documents(self) -> dict[str, dict[str, Any]]:
        documents = self._documents()
        if self.op not in SPLIT_SLOT_OPS:
            return documents
        # A slot's share: the engine's UED and ranker are the split engine's own.
        return {
            name: document
            for name, document in documents.items()
            if name.endswith((".kmd.json", ".udd.json", ".umd.json"))
        }

    def _documents(self) -> dict[str, dict[str, Any]]:
        ued: dict[str, Any] = {
            "version": DESCRIPTOR_VERSION,
            "id": self.ued_id,
            "name": f"hipkernel:{self.stem}",
        }
        # The graph schema the engine's matcher understands (SDK_VERSION_BY_OP): the
        # ingestor declines any graph whose schema floor is above it.
        if self.op in SDK_VERSION_BY_OP:
            ued["sdk_version"] = SDK_VERSION_BY_OP[self.op]
        kmd = kmd_fields(self.op, self.fields)

        # The dispatches of the extra packs of an op (``EXTRA_PACKS``): shared documents, authored with
        # every arch's pack of the op whether or not that arch has such rows.
        extra_udd = {
            f"{self.stem}_{suffix}.udd.json": {
                "version": DESCRIPTOR_VERSION,
                "id": self.descriptor_id("udd", f"/{suffix}"),
                "name": f"flydsl {self.op} {suffix} dispatch",
                "dispatch_symbol": f"{self.symbols}_{suffix}.dispatch",
            }
            for suffix in self.extra_packs
        }
        engine: dict[str, Any] = {
            **ued,
            "graph_match": {"native": f"{self.symbols}.graph_match"},
        }
        # These engines bind only implemented roles. Explicit L1 collection and
        # promotion do not need an unregistered native estimate in the shipped UED.
        has_default_estimate = (
            self.op not in GFX1250_OPS and self.op != GFX1250_BWD_DECODE
        )
        roles: RoleMaps = {
            "sort_kernel_catalog": {"default": [(None, self.uhd_id)]},
        }
        if has_default_estimate:
            roles["predict_engine"] = {
                "default": [(ENGINE_ESTIMATE_METRIC, self.estimate_uhd_id)]
            }
        bind_installed(roles, self.installed)
        # The UHD pipeline keys every role of an engine one way: once a ranker is bound for
        # an arch, it trains an estimate for that arch only if `predict_engine` binds the
        # arch too. So each such arch gets the estimate's slot, which the loader disables
        # just as it does under `default`. The ranker map is left alone: it is an input of
        # the selector revision every trained estimate is checked against, and this role
        # is not.
        if has_default_estimate:
            for arch in roles["sort_kernel_catalog"]:
                roles["predict_engine"].setdefault(
                    arch, [(ENGINE_ESTIMATE_METRIC, self.estimate_uhd_id)]
                )
        engine.update(role_maps(roles, self.installed))
        estimate = {}
        if has_default_estimate:
            estimate[f"{self.stem}_engine_estimate.uhd.json"] = estimate_document(
                self.estimate_uhd_id, self.op, f"{self.symbols}.engine_estimate"
            )
        knobs = knob_fields(self.op, self.fields)
        if self.op == GFX1250_BWD_DECODE:
            engine["version"] = SLOTTED_VERSION
            engine["slots"] = [
                {
                    "name": DECODE_SLOT,
                    "metadata": self.kmd_id,
                    "sort_kernel_catalog": engine.pop("sort_kernel_catalog"),
                    "knobs": knobs,
                }
            ]
        else:
            engine["metadata"] = self.kmd_id
            engine["knobs"] = knobs
        if self.op in GRAPH_CAPTURE_OPS:
            engine["behavior_notes"] = ["supports_graph_capture"]
        if self.op in DETERMINISTIC_OPS:
            engine["numerical_notes"] = []
        tag_operations(engine, self.op)

        return {
            **extra_udd,
            f"{self.stem}.kmd.json": {
                "version": DESCRIPTOR_VERSION,
                "id": self.kmd_id,
                "name": f"flydsl {self.op} variant fields",
                "fields": kmd,
            },
            f"{self.stem}.uhd.json": {
                "version": DESCRIPTOR_VERSION,
                "id": self.uhd_id,
                "name": f"flydsl {self.op} selector",
                # The engine's own native scorer, higher first, as the ingestor ranked
                # it before UHD models (RFC 0019): no trained model ships yet.
                "adapter": "native",
                "objective": "max",
                "native": {"symbol": f"{self.symbols}.score"},
            },
            f"{self.stem}.udd.json": {
                "version": DESCRIPTOR_VERSION,
                "id": self.udd_id,
                "name": f"flydsl {self.op} dispatch",
                "dispatch_symbol": f"{self.symbols}.dispatch",
            },
            f"{self.stem}.ued.json": engine,
            **estimate,
            f"{self.stem}_kernel_match.umd.json": {
                "version": DESCRIPTOR_VERSION,
                "id": self.umd_id,
                "name": f"flydsl {self.op}: kernel variant fits the graph",
                "scope": "kernel",
                "match_symbol": f"{self.symbols}.kernel_match",
            },
        }

    def provenance(self) -> dict[str, Any]:
        """What this pack's metadata is used for, stated honestly.

        Nothing is compiled in from a binding: the objects arrive pre-built from
        FlyDSL's own generator, so every field exists only to pick which
        pre-built object fits. `metadata_fields` empty and every field
        matcher-only is the exact shape of that claim, and the only shape the
        packer accepts from a producer that does not compile. Derived from the
        same field list the KMD is built from, so the two cannot drift apart.
        """
        return {
            "specialization_contract": {
                "schema_version": 1,
                "consumers": [
                    {
                        "engine_id": self.ued_id,
                        "kmd_id": self.kmd_id,
                        "metadata_fields": [],
                        "matcher_only_fields": list(self.fields),
                        "bindings": {},
                        "vocabulary": {},
                    }
                ],
            }
        }


def _require_packed_tile(entry: KernelEntry, bound: int) -> None:
    """A packed (``gqa_pack`` 1) dK/dV or merged row carries its resolved ``block_q``, which the engines' packed-span bound covers.

    The engines check the row's ``block_q`` against ``PACK_MAX_BLOCK_Q`` (``FlydslSdpaBwdNativeShared.hpp``) before launching it; a row
    whose tile is missing, not positive or above the bound would pass a graph check that assumes a smaller tile, so it is refused
    here, where the row is made. The value reaches the KMD and the KDP as the row's ``block_q`` knob.
    """
    if entry.op not in PACKED_TILE_OPS or entry.record["knobs"].get("gqa_pack") != 1:
        return
    block_q = entry.record["knobs"].get("block_q")
    if (
        isinstance(block_q, bool)
        or not isinstance(block_q, int)
        or not 0 < block_q <= bound
    ):
        raise HkpPackError(
            f"{entry.record['name']}: a packed row needs its resolved block_q in (0, {bound}] "
            f"(PACK_MAX_BLOCK_Q of {NATIVE_SHARED_HEADER.name}), got {block_q!r}"
        )


def _lds_tile_limits(entries: list[KernelEntry]) -> dict[str, int]:
    """Per dtype, the largest head-dim tile of a dQ row of @p entries that stages its bias in LDS (0 where none does)."""
    limits: dict[str, int] = {}
    for entry in entries:
        knobs = entry.record["knobs"]
        if knobs.get("bias_stage_resolved") == "lds":
            dtype = entry.record["dtype"]
            limits[dtype] = max(limits.get(dtype, 0), knobs["head_dim"])
    return limits


def kmd_knobs(entry: KernelEntry, lds_limits: dict[str, int]) -> dict[str, Any]:
    """The knobs of @p entry as its KMD spells them.

    The manifest spells an unset knob ``-1`` or ``"auto"`` and the build's resolutions as it measured them; the KMD says what a row serves:

    * ``bias_f32``: 1 for a FLOAT bias beside 16-bit Q/K/V, else 0;
    * ``u2`` becomes ``u2_role``: ``none``, ``dk`` (the dK-only object, which launches its dV-only partner) or ``dq`` (the V-head dQ);
    * ``bias_stage_resolved``: the build's ``lds`` or ``direct`` (``na`` without a bias), with ``direct`` split: ``direct`` where a
      staged row serves the graphs of the row too, ``direct_only`` where none does: every row that is not 16-bit, every FLOAT-bias
      row, and every row whose head-dim tile is above the largest tile of its dtype that stages (@p lds_limits).
    """
    knobs = dict(entry.record["knobs"])
    knobs.pop("schedule", None)
    if "bias_f32" in knobs:
        knobs["bias_f32"] = int(knobs["bias_f32"] == 1)
    if "u2" in knobs:
        role = {"auto": "none", "dk": "dk", "dq": "dq"}.get(knobs.pop("u2"))
        if role is None:
            raise HkpPackError(
                f"{entry.record['name']}: a dV-only row (u2=dv) is no KMD kernel; attach_dvonly pairs it with its dK-only row"
            )
        knobs["u2_role"] = role
    if knobs.get("bias_stage_resolved") == "direct" and (
        knobs.get("bias_f32") == 1
        or knobs["head_dim"] > lds_limits.get(entry.record["dtype"], 0)
    ):
        knobs["bias_stage_resolved"] = "direct_only"
    return knobs


def _fields_for_op(entries: list[KernelEntry], arch: str) -> dict[str, str]:
    """The metadata schema for an op, derived from its instances' knobs (``kmd_knobs``).

    Every instance must declare the same knob set, but for the knobs of ``KMD_DEFAULTS``, which a row may leave out: a schema is one shape, and an
    instance that carries a knob its siblings do not is a generator bug that
    would otherwise surface as a silently unselectable kernel.
    """
    fields: dict[str, str] = {}
    first: dict[str, Any] | None = None
    defaults = KMD_DEFAULTS.get(entries[0].op, {})
    limits = _lds_tile_limits(entries)
    for entry in entries:
        knobs = kmd_knobs(entry, limits)
        if arch != "gfx1250" and BWD_POLICY_FIELD in knobs:
            raise HkpPackError(f"{arch}: unexpected gfx1250 schedule in {entry.op}")
        if first is None:
            first = knobs
            fields["dtype"] = "string"
        # Rows differ only in the knobs of KMD_DEFAULTS, which a row may leave out.
        elif set(knobs) - set(defaults) != set(first) - set(defaults):
            raise HkpPackError(
                f"{entry.record['name']} declares knobs {sorted(knobs)} but its "
                f"siblings declare {sorted(first)}; one op is one schema"
            )
        for key, value in knobs.items():
            fields.setdefault(key, _metadata_type(value))
    # Keep ``u2_role`` before defaults and ``grid`` regardless of whether an arch's manifest
    # records ``grid`` explicitly before ``kmd_knobs`` appends ``u2_role``.
    if "u2_role" in fields and "grid" in fields:
        u2_type = fields.pop("u2_role")
        reordered_u2: dict[str, str] = {}
        for name, kind in fields.items():
            if name == "grid":
                reordered_u2["u2_role"] = u2_type
            reordered_u2[name] = kind
        fields = reordered_u2
    # The schema does not depend on which arch's rows are described, nor on which of them spell a default knob: it sits before ``grid``.
    for key, value in defaults.items():
        type_token = fields.pop(key, None) or _metadata_type(value)
        if "grid" in fields:
            reordered: dict[str, str] = {}
            for name, kind in fields.items():
                if name == "grid":
                    reordered[key] = type_token
                reordered[name] = kind
            fields = reordered
        else:
            fields[key] = type_token
    for name in fields:
        homes = [
            label
            for label, group in (
                ("GRAPH_DETERMINED_FIELDS", GRAPH_DETERMINED_FIELDS),
                ("SELECTION_FIELDS", SELECTION_FIELDS),
                ("TUNING_FIELDS", TUNING_FIELDS),
            )
            if name in group
        ]
        if len(homes) != 1:
            raise HkpPackError(
                f"{entries[0].op}: metadata field '{name}' must be in exactly one of "
                f"GRAPH_DETERMINED_FIELDS, SELECTION_FIELDS and TUNING_FIELDS "
                f"(found in {homes or 'none'}); only TUNING_FIELDS and the op's "
                f"ALTERNATIVE_KNOBS and FORWARD_ALTERNATIVE_KNOBS become knobs"
            )
    return fields


def extra_pack(entry: KernelEntry) -> str | None:
    """The dispatch suffix of the extra pack (``EXTRA_PACKS``) @p entry belongs to, None for a row of its op's standard pack.

    A dQ or merged row that stores dB through a reduce is ``reduce``; a V-head dQ row (``u2=dq``) is ``u2``; a dK-only row (it has a
    dV-only partner) is ``u2``; a sink-twin prep row (it has a dSink reduce) is ``sink``.
    """
    companions = entry.companions or {}
    if entry.op == "sdpa_bwd_dq":
        if entry.record["knobs"].get("u2") == "dq":
            return "u2"
        if SPLIT_REDUCE_ROLE in companions:
            return "split_kv"
        return "reduce" if REDUCE_ROLE in companions else None
    if entry.op == "sdpa_bwd_merged":
        return "reduce" if REDUCE_ROLE in companions else None
    if entry.op == "sdpa_bwd_dkdv":
        if "merge" in companions:
            return "c2"
        if DVONLY_ROLE in companions:
            return "u2"
        return "split_q" if SPLIT_REDUCE_ROLE in companions else None
    if entry.op == "sdpa_bwd_prep":
        return "sink" if DSINK_REDUCE_ROLE in companions else None
    return None


def _arch_documents(
    entries: list[KernelEntry], op: OpDescriptors, arch: str
) -> dict[str, dict[str, Any]]:
    """One arch's pack of an op: its KDP, holding one inline ``hsaco`` UKD per object.

    Inline rather than one file per object: no UKD is shared between packs, the
    specialization contract is declared once on the KDP and inherited by every
    kernel, and the packaging probes take only inline UKDs.
    """
    kernels: list[dict[str, Any]] = []
    extra_kernels: dict[str, list[dict[str, Any]]] = {}
    limits = _lds_tile_limits(entries)
    # A generic target's objects run on every member, so the pack and each UKD
    # list them all and the packer ships the bytes into each member's shard.
    runs_on = list(families.members(arch))

    bound = pack_max_block_q()
    for entry in entries:
        record = entry.record
        _require_packed_tile(entry, bound)
        # Named as it was when these were emitted in shipped form, where the
        # string was the archive key, so the id did not change with the form.
        ukd_id = _uuid(f"ukd/{arch}/{entry.op}/{record['file']}")

        metadata = {"dtype": record["dtype"]}
        for key, value in kmd_knobs(entry, limits).items():
            metadata[key] = _metadata_value(key, value)

        document = {
            "version": DESCRIPTOR_VERSION,
            "id": ukd_id,
            "name": record["name"],
            "arch": runs_on,
        }
        if entry.companions is None:
            document["kernel_source"] = {
                "kind": "hsaco",
                # Beside the KDP: the packer resolves an inline kernel's file
                # relative to the folder of the KDP that holds it.
                "file": record["file"],
                "symbol": record["symbol"],
            }
        else:
            # A row launched through `sources`: its own object, then its dBias reduce (a dB-storing dQ or merged row: a
            # standalone companion object on gfx11, a second kernel of the row's own object on gfx950), its dV-only partner (a
            # dK-only row), its tail-zero companion and its dSink reduce (a sink-twin prep row), in launch order.
            reduce = entry.companions.get(REDUCE_ROLE)
            if (
                reduce is not None
                and record["knobs"]["reduce_symbol"] != reduce["symbol"]
            ):
                raise HkpPackError(
                    f"{record['name']}: reduce_symbol {record['knobs']['reduce_symbol']!r} "
                    f"is not the symbol {reduce['symbol']!r} of its dbias_reduce source"
                )
            document["sources"] = {
                (
                    "producer" if "merge" in entry.companions else LAUNCH_NAME[entry.op]
                ): {
                    "kind": "hsaco",
                    "file": record["file"],
                    "symbol": record["symbol"],
                },
                **{
                    role: {
                        "kind": "hsaco",
                        "file": entry.companions[role]["file"],
                        "symbol": entry.companions[role]["symbol"],
                    }
                    for role in (
                        REDUCE_ROLE,
                        DVONLY_ROLE,
                        SPLIT_REDUCE_ROLE,
                        TAILZERO_ROLE,
                        DSINK_REDUCE_ROLE,
                        "merge",
                    )
                    if role in entry.companions
                },
            }
        document["metadata"] = metadata
        document["priority"] = record["priority"]
        suffix = extra_pack(entry)
        (kernels if suffix is None else extra_kernels.setdefault(suffix, [])).append(
            document
        )

    def pack(suffix: str, dispatch: str, descriptors: list[dict[str, Any]]):
        kdp = {
            "version": DESCRIPTOR_VERSION if op.slot is None else SLOTTED_VERSION,
            "id": _uuid(f"kdp/{op.op}/{arch}{suffix}"),
            "name": f"flydsl {op.op} kernels ({arch})",
            "arch": runs_on,
            "matchers": [op.umd_id],
            "engine": op.ued_id,
            "dispatch": dispatch,
            "provenance": op.provenance(),
            "kernelDescriptors": descriptors,
        }
        if op.slot is not None:
            kdp["slot"] = op.slot
        return kdp

    documents = {f"{op.stem}.kdp.json": pack("", op.udd_id, kernels)}
    for suffix, rows in sorted(extra_kernels.items()):
        if suffix not in op.extra_packs:
            raise HkpPackError(f"{op.op} has no {suffix} dispatch for its rows")
        documents[f"{arch}.{op.extra_packs[suffix]}.kdp.json"] = pack(
            f"/{suffix}", op.descriptor_id("udd", f"/{suffix}"), rows
        )
    return documents


def _require_injective_slot(op: OpDescriptors, kdps: list[dict[str, Any]]) -> None:
    """A slot's KMD tuples are unique among its kernels, across the packs of the slot.

    The loader drops a slotted pack whose metadata tuple repeats one in its slot, so a
    generator that emitted two such rows would ship neither silently.
    """
    seen: dict[str, str] = {}
    for kernel in (k for kdp in kdps for k in kdp["kernelDescriptors"]):
        key = json.dumps(kernel["metadata"], sort_keys=True)
        if key in seen:
            raise HkpPackError(
                f"slot '{op.slot}' ({op.op}): {kernel['name']} and {seen[key]} have the "
                f"same metadata {key}; a slot's kernels must differ in their metadata"
            )
        seen[key] = kernel["name"]


def _require_disjoint_ids(slots: dict[str, list[dict[str, Any]]]) -> None:
    """No kernel id (nor pack id) appears in two slots of the engine, or twice in one."""
    owner: dict[str, str] = {}
    for slot, kdps in slots.items():
        ids = [
            identity
            for kdp in kdps
            for identity in (kdp["id"], *(k["id"] for k in kdp["kernelDescriptors"]))
        ]
        for identity in ids:
            if identity in owner:
                raise HkpPackError(
                    f"id {identity} is used by slot '{owner[identity]}' and slot '{slot}'"
                    if owner[identity] != slot
                    else f"id {identity} is used twice in slot '{slot}'"
                )
            owner[identity] = slot


class SplitEngine:
    """The split engine's descriptor-only content: its UED 1.1 and engine estimate.

    Each slot names its own KMD. The gradient slots also enroll the gfx1250
    policy field: co-applicable implementations can share their launch
    geometry, so enumeration needs that field to distinguish them.
    The engine has no ranker (the loader falls back to priority, then id), no
    top-level ``metadata``, ``sort_kernel_catalog``, ``knobs`` or
    ``predict_applicable_kernels``, and does not author the serialization note: the runtime
    computes it from the dispatch handlers of the slots' packs. Its estimate is engine-level
    and models the whole program (RFC 0021): like every engine's, the `default` slot plus
    each trained model installed under ``sdpa_bwd_split/heuristics/``.
    """

    def __init__(
        self,
        slot_ops: dict[str, OpDescriptors],
        engine_id: str,
        installed: RoleMaps | None = None,
    ) -> None:
        self.ued_id = engine_id
        self.slot_ops = slot_ops
        self.stem = f"flydsl_{SPLIT_ENGINE}"
        self.symbols = f"hipkernel.{self.stem}"
        self.estimate_uhd_id = _uuid(f"uhd/{SPLIT_ENGINE}/predict_engine")
        self.installed = installed or {}
        # A slot ranker belongs to one slot (RFC 0021), which the installed layout has no
        # level for; binding one engine-wide would order every slot's catalog with it.
        if "sort_kernel_catalog" in self.installed:
            raise HkpPackError(
                f"{SPLIT_ENGINE}: a sort_kernel_catalog model is installed, but the split "
                "engine ranks per slot; only predict_engine models bind engine-wide"
            )

    def documents(self) -> dict[str, dict[str, Any]]:
        roles: RoleMaps = {
            "predict_engine": {
                "default": [(ENGINE_ESTIMATE_METRIC, self.estimate_uhd_id)]
            },
        }
        bind_installed(roles, self.installed)
        ued: dict[str, Any] = {
            "version": SLOTTED_VERSION,
            "id": self.ued_id,
            "name": f"hipkernel:{self.stem}",
            "sdk_version": SDK_VERSION_BY_OP[SPLIT_ENGINE],
            "graph_match": {"native": f"{self.symbols}.graph_match"},
            "shared_workspace": SPLIT_SHARED_WORKSPACE,
            **role_maps(roles, self.installed),
            "slots": [
                {
                    "name": slot.slot,
                    "metadata": slot.kmd_id,
                    "knobs": knob_fields(slot.op, slot.fields),
                }
                for slot in self.slot_ops.values()
            ],
        }
        if SPLIT_ENGINE in GRAPH_CAPTURE_OPS:
            ued["behavior_notes"] = ["supports_graph_capture"]
        if SPLIT_ENGINE in DETERMINISTIC_OPS:
            ued["numerical_notes"] = []
        tag_operations(ued, SPLIT_ENGINE)
        return {
            f"{self.stem}.ued.json": ued,
            f"{self.stem}_engine_estimate.uhd.json": estimate_document(
                self.estimate_uhd_id, SPLIT_ENGINE, f"{self.symbols}.engine_estimate"
            ),
        }


def _derived_backward_ued(split):
    # Models and determinism claims belong to the engine that was qualified. The operation
    # tags belong to the derived engine's own matcher: its builder stamps them.
    derived = {
        key: value
        for key, value in split.items()
        if key
        in {
            "version",
            "id",
            "name",
            "sdk_version",
            "graph_match",
            "shared_workspace",
            "slots",
            "behavior_notes",
        }
    }
    # These fixed schedules carry explicit alignment but no ragged offsets or
    # runtime scale. Do not advertise the split pack's backward extensions.
    derived["sdk_version"] = "1.3.0"
    return derived


def _selective_backward_documents(folders, slot_packs, arch):
    """Emit the cap-selective engine without changing incumbent rows or IDs."""
    split_ued = folders[Path(SPLIT_ENGINE)]["flydsl_sdpa_bwd_split.ued.json"]
    engine = "sdpa_bwd_selective"
    engine_id = _uuid(f"ued/{engine}")
    ued = {
        **_derived_backward_ued(split_ued),
        "id": engine_id,
        "name": f"hipkernel:flydsl_{engine}",
    }
    tag_operations(ued, engine)
    folders[Path(engine)] = {f"flydsl_{engine}.ued.json": ued}
    for slot, packs in slot_packs.items():
        selected = []
        for pack in packs:
            rows = pack["kernelDescriptors"]
            for row in tuple(rows):
                meta = row["metadata"]
                policy = meta.get("bwd_policy")
                if slot == "dkdv" and policy in (2, 6, 7, 9):
                    selected.append((pack, row, {2: 10, 6: 11, 7: 12, 9: 9}[policy]))
                    if policy != 9:
                        # Preserve the order of every full split.
                        row["priority"] += 1
                elif (
                    (policy == 13 and slot in ("dkdv", "dq"))
                    or (policy == 17 and slot == "dkdv")
                    or (
                        policy == GFX1250_BWD_D128_TDM_RING_POLICY
                        and slot in ("dkdv", "dq")
                        and not meta["causal"]
                    )
                ):
                    selected.append((pack, row, policy))
                else:
                    if slot == "dq" and policy == 3:
                        selected.append((pack, row, policy))
                    elif slot == "prep" and (
                        meta["dtype"],
                        meta["head_dim"],
                        meta["floor"],
                    ) == ("bf16", 128, "96"):
                        selected.append((pack, row, None))
                if policy in (9, 13, 17) or (
                    policy == GFX1250_BWD_D128_TDM_RING_POLICY and not meta["causal"]
                ):
                    rows.remove(row)
        if len(selected) != {"dkdv": 7, "dq": 3, "prep": 1}[slot]:
            raise HkpPackError(
                f"{arch}: missing or ambiguous selective backward {slot} rows"
            )
        groups = {}
        for template, row, policy in selected:
            # dK/dV's ordinary dispatcher is distinct from the producer/merge ABI.
            suffix = (
                "unmasked-dkdv"
                if slot == "dkdv"
                and policy in (13, 17, GFX1250_BWD_D128_TDM_RING_POLICY)
                else slot
            )
            first, clones = groups.setdefault(suffix, (template, []))
            if first is not template:
                raise HkpPackError(
                    f"{arch}: selective backward {suffix} has different dispatchers"
                )
            metadata = dict(row["metadata"])
            if policy is not None:
                metadata["bwd_policy"] = policy
            clones.append(
                {
                    **row,
                    "id": _uuid(f"kernel/sdpa_bwd_selective/{row['id']}"),
                    "metadata": metadata,
                }
            )
        for suffix, (template, clones) in groups.items():
            contract = template["provenance"]["specialization_contract"]
            folders[Path(f"sdpa_bwd_{slot}") / arch][f"selective-{suffix}.kdp.json"] = {
                **template,
                "id": _uuid(f"kdp/sdpa_bwd_selective/{suffix}"),
                "name": f"flydsl selective backward {suffix}",
                "engine": engine_id,
                "kernelDescriptors": clones,
                "provenance": {
                    "specialization_contract": {
                        **contract,
                        "consumers": [
                            {**consumer, "engine_id": engine_id}
                            for consumer in contract["consumers"]
                        ],
                    }
                },
            }


def _direct_backward_engine_documents(split):
    """The two-stage engine has no prep slot or shared workspace."""
    engine = "sdpa_bwd_direct"
    stem = f"flydsl_{engine}"
    engine_id = _uuid(f"ued/{engine}")
    ued = {**_derived_backward_ued(split), "id": engine_id, "name": f"hipkernel:{stem}"}
    ued.pop("shared_workspace")
    ued["graph_match"] = {"native": f"hipkernel.{stem}.graph_match"}
    ued["slots"] = [slot for slot in split["slots"] if slot["name"] != "prep"]
    tag_operations(ued, engine)
    return {f"{stem}.ued.json": ued} | {
        f"{stem}_{slot}.udd.json": {
            "version": DESCRIPTOR_VERSION,
            "id": _uuid(f"udd/{engine}/{slot}"),
            "name": f"flydsl direct backward {slot} dispatch",
            "dispatch_symbol": f"hipkernel.{stem}.{slot}.dispatch",
        }
        for slot in ("dkdv", "dq")
    }


def _direct_backward_documents(folders, slot_packs, arch):
    """Move the tight-pitch rows out of the incumbent packs."""
    engine = "sdpa_bwd_direct"
    split = folders[Path(SPLIT_ENGINE)]["flydsl_sdpa_bwd_split.ued.json"]
    folders[Path(engine)] = _direct_backward_engine_documents(split)
    engine_id = _uuid(f"ued/{engine}")
    for slot in ("dkdv", "dq"):
        matches = [
            (pack, row)
            for pack in slot_packs[slot]
            for row in pack["kernelDescriptors"]
            if row["metadata"].get("bwd_policy") in GFX1250_BWD_DIRECT_SCHEDULES
        ]
        if len(matches) != len(GFX1250_BWD_DIRECT_SCHEDULES):
            raise HkpPackError(
                f"{arch}: missing or ambiguous direct backward {slot} rows"
            )
        template = matches[0][0]
        rows = []
        for pack, row in matches:
            if pack is not template:
                raise HkpPackError(
                    f"{arch}: direct backward {slot} has different source packs"
                )
            pack["kernelDescriptors"].remove(row)
            rows.append(row)
        dispatch_id = _uuid(f"udd/{engine}/{slot}")
        contract = template["provenance"]["specialization_contract"]
        folders[Path(f"sdpa_bwd_{slot}") / arch][f"direct-{slot}.kdp.json"] = {
            **template,
            "id": _uuid(f"kdp/{engine}/{slot}"),
            "engine": engine_id,
            "dispatch": dispatch_id,
            "name": f"flydsl direct backward {slot}",
            "kernelDescriptors": rows,
            "provenance": {
                "specialization_contract": {
                    **contract,
                    "consumers": [
                        {**consumer, "engine_id": engine_id}
                        for consumer in contract["consumers"]
                    ],
                }
            },
        }


def build_documents(
    entries: list[KernelEntry], arch: str, content_dir: Path | None = None
) -> dict[Path, dict[str, dict[str, Any]]]:
    """Every document for `arch`, grouped by the folder (relative to the content
    root) it is written into. Installed models are read from `content_dir`
    (default: the provider's content root)."""
    if content_dir is None:
        content_dir = CONTENT_DIR
    by_op: dict[str, list[KernelEntry]] = {}
    for entry in entries:
        by_op.setdefault(entry.op, []).append(entry)

    folders: dict[Path, dict[str, dict[str, Any]]] = {}
    fields_by_op = {
        op: _fields_for_op(op_entries, arch) for op, op_entries in by_op.items()
    }
    split_dir = Path(SPLIT_ENGINE)
    split_id = None
    if any(op in by_op for op in SPLIT_SLOT_OPS):
        # With a slot missing this id is provisional: the per-op checks below run first,
        # then the arch is refused for the missing slot.
        split_id = split_ued_id({op: fields_by_op.get(op, {}) for op in SPLIT_SLOT_OPS})
    slot_ops: dict[str, OpDescriptors] = {}
    slot_packs: dict[str, list[dict[str, Any]]] = {}
    for op_name, op_entries in sorted(by_op.items()):
        fields = fields_by_op[op_name]
        engine_id = split_id if op_name in SPLIT_SLOT_OPS else ued_id(op_name, fields)
        installed = installed_models(content_dir / op_name, engine_id)
        op = OpDescriptors(op_name, fields, installed, engine_id)
        folders.setdefault(Path(op_name), {}).update(op.documents())
        folders[Path(op_name) / arch] = pack = _arch_documents(op_entries, op, arch)
        if op_name in SPLIT_SLOT_OPS:
            assert op.slot is not None
            slot_ops[op_name] = op
            slot_packs[op.slot] = [
                document
                for name, document in pack.items()
                if name.endswith(".kdp.json")
            ]
            _require_injective_slot(op, slot_packs[op.slot])

    if slot_ops:
        missing = [op for op in SPLIT_SLOT_OPS if op not in slot_ops]
        if missing:
            raise HkpPackError(
                f"{arch}: the split engine's slots are {list(SPLIT_SLOT_OPS)}; "
                f"no content for {missing}"
            )
        _require_disjoint_ids(slot_packs)
        engine = SplitEngine(
            {op: slot_ops[op] for op in SPLIT_SLOT_OPS},
            split_id,
            installed_models(content_dir / split_dir, split_id),
        )
        folders.setdefault(split_dir, {}).update(engine.documents())
        if arch == "gfx1250":
            _selective_backward_documents(folders, slot_packs, arch)
            _direct_backward_documents(folders, slot_packs, arch)
    return folders


def _serialize(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2) + "\n"


def _descriptor_files(folder: Path) -> list[Path]:
    """The descriptor files directly in `folder` -- never manifest.json."""
    return sorted(
        path for path in folder.glob("*.json") if type_from_filename(path) is not None
    )


def _write(content_dir: Path, folders: dict[Path, dict[str, dict[str, Any]]]) -> None:
    for rel, documents in sorted(folders.items()):
        folder = content_dir / rel
        folder.mkdir(parents=True, exist_ok=True)
        for name, document in sorted(documents.items()):
            (folder / name).write_text(_serialize(document), encoding="utf-8")

        # A descriptor whose object no longer exists names a file the packer
        # cannot find, so leaving one behind fails the build rather than the
        # regeneration. Regeneration owns the descriptors in these folders --
        # and only those: the manifest and the objects beside them are the
        # generators'.
        for stale in _descriptor_files(folder):
            if stale.name not in documents:
                print(f"  removing stale descriptor: {rel / stale.name}")
                stale.unlink()


def _check(
    content_dir: Path, folders: dict[Path, dict[str, dict[str, Any]]]
) -> list[str]:
    """Compare the checked-in descriptors against what the objects derive."""
    problems: list[str] = []
    for rel, documents in sorted(folders.items()):
        folder = content_dir / rel
        present = {path.name for path in _descriptor_files(folder)}
        for name, document in sorted(documents.items()):
            path = folder / name
            if not path.is_file():
                problems.append(f"{rel / name}: missing")
            elif path.read_text(encoding="utf-8") != _serialize(document):
                problems.append(
                    f"{rel / name}: differs from what the objects derive; regenerate"
                )
        for extra in sorted(present - set(documents)):
            problems.append(f"{rel / extra}: names no object in the manifest")
    return problems


def _refresh_default_contracts(
    content_dir: Path, folders: dict[Path, dict[str, dict[str, Any]]]
) -> int:
    """Refresh only exhaustive matcher declarations for newly defaulted KMD fields.

    Validate the entire migration before writing anything. Restored DVC pins remain
    authoritative: any drift outside the declaration requires normal regeneration.
    """
    updates: list[tuple[Path, str]] = []
    for rel, documents in sorted(folders.items()):
        present = {path.name for path in _descriptor_files(content_dir / rel)}
        if present != set(documents):
            raise HkpPackError(f"{rel}: missing or stale descriptors; regenerate")
        for name, expected in sorted(documents.items()):
            path = content_dir / rel / name
            text = path.read_text(encoding="utf-8")
            wanted = _serialize(expected)
            if text == wanted:
                continue
            if type_from_filename(path) != "kdp":
                raise HkpPackError(f"{rel / name}: non-contract drift; regenerate")
            actual = json.loads(text)
            try:
                (old,) = actual["provenance"]["specialization_contract"]["consumers"]
                (new,) = expected["provenance"]["specialization_contract"]["consumers"]
                old_fields = old["matcher_only_fields"]
                new_fields = new["matcher_only_fields"]
                added = set(new_fields) - set(old_fields)
                defaults = KMD_DEFAULTS.get(rel.parts[0], {})
                if (
                    not added
                    or not added <= defaults.keys()
                    or set(old_fields) - set(new_fields)
                    or len(old_fields) != len(set(old_fields))
                ):
                    raise HkpPackError(
                        f"{rel / name}: not an additive default contract migration"
                    )
                old["matcher_only_fields"] = new_fields
            except (KeyError, TypeError, ValueError) as exc:
                raise HkpPackError(
                    f"{rel / name}: invalid specialization contract"
                ) from exc
            if actual != expected:
                raise HkpPackError(f"{rel / name}: non-contract drift; regenerate")
            # Require exact generator bytes apart from this single field list.
            unchanged = json.loads(wanted)
            unchanged["provenance"]["specialization_contract"]["consumers"][0][
                "matcher_only_fields"
            ] = old_fields
            if text != _serialize(unchanged):
                raise HkpPackError(f"{rel / name}: non-contract byte drift; regenerate")
            updates.append((path, wanted))
    for path, text in updates:
        path.write_text(text, encoding="utf-8")
    return len(updates)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify the authored descriptors for FlyDSL kernels"
    )
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        help="Content directory arch: an LLVM generic target (gfx11-generic) or a "
        "concrete one",
    )
    parser.add_argument(
        "--content-dir",
        type=Path,
        default=CONTENT_DIR,
        help=f"FlyDSL content root holding <op>/<arch>/ (default: {CONTENT_DIR})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate the checked-in descriptors and exit; write nothing",
    )
    mode.add_argument(
        "--refresh-default-contracts",
        action="store_true",
        help="Migrate only KDP matcher declarations for added shared KMD defaults; "
        "refuse all other descriptor drift",
    )
    parser.add_argument(
        "--generic-targets-json",
        type=Path,
        default=DEFAULT_TABLE_PATH,
        help="The plugin SDK's generic-target table, as the packer reads it (CMake "
        "passes HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON; default: the copy in "
        "this source tree)",
    )
    args = parser.parse_args()

    try:
        entries = collect(args.content_dir, args.arch)
        require_rne_pins(entries)
        folders = build_documents(entries, args.arch, args.content_dir)
        if args.refresh_default_contracts:
            count = _refresh_default_contracts(args.content_dir, folders)
            print(f"Refreshed {count} default-field contract(s) for {args.arch}")
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        HkpPackError,
        GeneratorError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not args.check and not args.refresh_default_contracts:
        count = sum(len(documents) for documents in folders.values())
        print(f"Writing {count} descriptor(s) for {args.arch}...")
        _write(args.content_dir, folders)

    problems = _check(args.content_dir, folders)
    if problems:
        for problem in problems:
            print(f"  DESCRIPTOR FAIL: {problem}", file=sys.stderr)
        print(
            f"Error: {len(problems)} descriptor(s) disagree with the objects under "
            f"{args.content_dir}",
            file=sys.stderr,
        )
        return 1

    # The packer's own authoring validator, over the whole FlyDSL folder: shapes,
    # enums, reserved names, and that every id a KDP references resolves.
    try:
        load_flat_input(
            args.content_dir,
            GenericTargets.load(args.generic_targets_json),
            log=lambda *a, **k: None,
        )
    except HkpPackError as exc:
        print(f"Error: descriptor validation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Validated {len(entries)} kernel descriptor(s) for {args.arch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
