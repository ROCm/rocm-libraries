# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Build the CDNA SDPA backward code objects from ``Spec`` strings (``_sdpa_bwd_spec``).

The split ops (prep, dkdv, dq) also build ``gfx11-generic`` (their generator modules pass that arch to
``_sdpa_bwd_rdna_build``, which reuses this module's pool, parameter lists and helpers: ``run_op``'s ``other_arches``) and gfx942 and
gfx90a (``_sdpa_bwd_split_build``: the fp32 rows are built here, the 16-bit rows by ``_sdpa_bwd_rdna_build``).

Two entry points share one compile:

    python -m generators._sdpa_bwd_cdna_build --specs specs.csv --arch gfx950 --out-dir /path/to/empty
    python -m generators.gen_sdpa_bwd_<kind> --arch gfx950 --out-dir /path/to/content-root

The first builds the Specs of a CSV (``spec`` column). The second is the generator of
one backward op (``run_op``): it builds the op's rows of ``_instances`` and writes
``<content-root>/<op>/gfx950/`` with the objects, ``manifest.json`` and ``SOURCE.md``,
the layout of the other generators. Each spec is compiled once, in its own process slot
(``_parallel``: ``FLYDSL_GEN_JOBS`` sets the worker count), and the object is recovered
from the compile's cache artifact (cache mode, not FlyDSL's IR-dump mode). A compile prints the SGPR greedy-allocation MIR (``print-after=greedy``)
into a file of its own, and ``tools/sdpa_bwd_gate.py`` gates the delivered object and
that dump in a subprocess: the resource row, the #1087 detectors and the R-MIR scan.
Per spec the outcome is:

* ``ok``          the object was extracted, checked against its declared kernarg
                  layout and gated;
* ``dual_object`` the dump holds two different objects and the extractor refused to choose;
* ``error``       anything else (an invalid spec, a build, compile, check or gate failure).

Nondeterministic builds
-----------------------

LLVM's optimisation of some kernels' IR is not deterministic: identical MLIR can give different optimised IR in a fresh
process, so rebuilding identical sources can give a different object than the sweep's pin. The 16-bit dQ and dK/dV modules
are also compiled for a second target (``gfx950`` with ``{fast, unsafe_math}``, from their ``_COMPILE_HINTS``), so the same bug
surfaces as ``dual_object`` when the two embedded objects differ: the extractor refuses them and nothing chooses one (the runtime
loads the first). One list and one policy cover every arch of the backward ops (gfx950, gfx11-generic, gfx942, gfx90a) and both symptoms.

The list is ``tests/data/sdpa_bwd_nondeterministic.csv`` (``_sdpa_bwd_nondet``, its schema and loader). A row is listed when
sampling (N = 6 fresh-process builds of every tuned row, under the regeneration conditions: ``FLYDSL_GEN_JOBS=28``, gfx950 dQ at 8)
showed more than one whole-object sha (the pin counted) or any ``dual_object``. Its ``kind`` says which symptom was seen
(``variants``, ``dual_object``, ``both``). The pin of a listed row is its existing pin: the sweep keeps its own ``KNOWN_NONDET``, the
renderer installs no list, and the in-tree list is the authority. The policy, applied by ``generate`` (and ``tools/sdpa_bwd_gate.py``
for the combined rows):

* Every listed row ships its stored pin; a variant is a build-gate tolerance and is never shipped (so no variant needs device validation).
  A listed standalone row ships the sweep's pin (``ship: pin``, ``pin_reason: nondeterministic``). Its build runs once, for the manifest
  (``rebuilt_sha256``), is never retried, and a ``dual_object`` build is no error; a rebuild that exists must be the pin or a recorded
  variant, by whole object (``variant_sha256s``) or by main function (``variant_function_sha256s``), else the run stops (C9: the list is incomplete).
* A listed combined row (the dB-storing ``bias`` rows below) ships the combined object stored in the shipped content: the file and sha256
  its ``manifest.json`` records (``stored_dir``, ``--stored-dir``: the content root as it was before the regeneration, kept aside because the
  run needs an empty output directory). A missing object, or one whose sha256 disagrees with its manifest, stops the run. Its rebuild must still
  pass ``pin_gate`` (main-function sha the pin's or one of its ``variant_function_sha256s``, resources unchanged); a ``dual_object`` build, or a
  red per-kernel gate, is rebuilt in a fresh process up to ``_ATTEMPTS`` builds in all. The manifest records the rebuild's ``pin_gate`` and
  ``rebuilt_sha256``; the object's own R-MIR scan was made when it was first built, so the record says ``not scanned``.
* An unlisted row whose build differs from its pin (a standalone object that is not the pin, or a combined row whose gate is red), or
  that is still ``dual_object`` after ``_ATTEMPTS`` builds, stops the run: the list is incomplete. The fix is to sample the row and list it
  (``python -m generators._sdpa_bwd_nondet merge``), never to retry harder.
* ``tests/data/sdpa_bwd_pinned_exceptions.csv`` keeps only rows pinned for another reason (``known-bad-fresh-build``); a row in both lists
  ships its pin with the exception's reason.
  A combined exception row ships the stored combined object like a listed combined row (its ``pin_sha256`` is that object's), but its
  rebuild is not held to ``pin_gate`` and is never repeated: the rebuild is the known-bad build.
* ``tools/sdpa_bwd_compare.py`` reads the same list: a listed ``dual_object`` is reported, not red.

Membership is by sampling only (the dQ-causal family is the usual suspect, not a rule). ``tools/sdpa_bwd_compare.py`` compares the
shipped objects with the sweep's pins (``tests/data/sdpa_bwd_reference.csv``) and decides which differences are red.

The dB-storing ``bias`` rows of ``sdpa_bwd_merged`` and ``sdpa_bwd_dq`` (``store_db`` unset; every fp32 bias dQ row)
build one object with two kernels: the merged or dQ kernel and the dBias reduce kernel (``reduce_symbol``); a
``store_db=0`` object never writes dB, so it never launches the reduce and holds its kernel alone. A combined
object's per-kernel gate (``tools/sdpa_bwd_gate.py``) holds the main kernel's function bytes and resource row to its
standalone pin and the reduce kernel's resource row to the reduce pin; the reduce is compiled under the main
module's LLVM options, so its bytes are not compared. For an fp32 dQ object those options differ from the
standalone fp32 reduce's, so its reduce is gated against a standalone fp32 reduce built under the dQ module's
options (``_fp32_reduce_reference``). The four pinned ops (``sdpa_bwd_{prep,dkdv,dq,merged}``) take ``--reference-dir``, the directory of the pinned objects; no other op takes one. A row that
ships its build and does not build (``error``, or ``dual_object`` after the rebuilds), a red R-MIR verdict,
an object that was not scanned, or a red per-kernel gate stops the run, and nothing is shipped.

R-MIR policy (every build path of a gfx950, gfx942 or gfx90a object: this module's ``--specs`` mode and the four shipped ops, the tail-zero
generator, and the sweep's ``tools/manifest.py``):

* A freshly built object is always scanned; ``not scanned`` fails like a red verdict. A stored pin (``ship: pin``, or a stored
  combined object) is not rebuilt for shipping and is recorded ``not scanned``; it ships only when its reference row records the pin's own scan
  (``rmir_scan`` in ``tests/data/sdpa_bwd_reference.csv``: ``clean``, a sweep scan whose dump build is the pinned object with no finding, or
  ``exception``), else the run stops. A nondeterministic pin whose own rebuild is red also stops the run. A pinned exception
  (``known-bad-fresh-build``) is covered by a device screen of the pin, recorded in its ``evidence``.
* ``tools/rmir_known.csv`` exempts no merged spec.
* The detector reads gfx950, gfx942 and gfx90a objects. gfx11 objects have no R-MIR scan; they must be their S1 pin byte for byte (``REGEN.md``).

The dQ and merged ops also list the tail-zero objects (one per dtype) under ``companions`` of their manifest (``write_companions``): the dQ
build keeps them (``gen_sdpa_bwd_dq.py`` builds them; on gfx942 and gfx90a ``_sdpa_bwd_split_build`` does), the merged build lists the dQ
folder's (``dq_tailzero_companions``; dQ is generated first). They have no pin and no reference row: ``gen_sdpa_bwd_tailzero.py`` is their provenance, so the pin and reference requirements above
do not reach them.

The kernels are the ones under ``kernels_src/kernels/attention_bwd_cdna/``. Each is
traced with no tensors: the launchers take raw pointers and integers, so the arguments
are synthesised from the launcher's own signature. Every build constructs a fresh
launcher (a reused JitFunction is a cache hit) and compiles into a fresh cache directory, in a worker process of its own (``_parallel``).

The exit status is 0 when every spec is ``ok`` or ``dual_object``, and 1 when any is ``error``,
an ``ok`` object has a red R-MIR verdict (a ``STOP:`` line names it; ``results.csv`` still lists it) or was not scanned,
a compile worker dies, or the arch is refused.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from . import _flydsl_env as env
from ._codeobject import (
    GeneratorError,
    arg_records,
    describe,
    hkp_pack_module,
    kernel_names,
    verify_arch,
    verify_generic,
)
from ._extract_hsaco import HsacoExtractionError, hsaco_from_compiled
from ._instances import SDPA_BWD_REDUCE_SYMBOL, instances_for
from ._manifest import (
    FLYDSL_DIR,
    MANIFEST_NAME,
    _dumps,
    refresh_source_md,
    sha256,
    source_md_path,
    write_op_manifest,
)
from . import _parallel
from . import _sdpa_bwd_nondet as nondet
from ._sdpa_bwd_spec import (  # noqa: F401  (LADDER is part of this module's surface)
    ARCHES,
    FP32,
    KERNELS,
    LADDER,
    LDS_LIMIT_BYTES,
    Spec,
    U2_SPLIT_Q_SYMBOLS,
    U2_SYMBOLS,
    dbias_reduce_spec,
    family,
    rung_below,
    to_spec,
)

# The kernels of the split engine's slots: their rows carry `grid`.
SPLIT_KERNELS = ("prep", "dkdv", "dq")

# The arches each op is built for here: the CDNA-family rows of each (gfx942 and gfx90a: their fp32 rows, with the RDNA family
# building the 16-bit ones, ``_sdpa_bwd_split_build``). One entry per op, by `sdpa_bwd_<kernel>`.
_OP_ARCHES = {
    f"sdpa_bwd_{kernel}": (
        ARCHES
        if kernel == "dsink_reduce"
        else ("gfx950", "gfx942", "gfx90a") if kernel in SPLIT_KERNELS else ("gfx950",)
    )
    for kernel in KERNELS
}

# Error-message marker used to classify dual-object compilation failures.
_DUAL_OBJECT_MARK = "embedded objects are not identical"

_RESULT_COLUMNS = (
    "hash",
    "spec",
    "status",
    "sha256",
    "detail",
    "spill_findings",
    "other_findings",
)

# The gates of one delivered object (resources, #1087, R-MIR), run as a subprocess
# so that editing them restamps no object.
_GATE_TOOL = FLYDSL_DIR / "tools" / "sdpa_bwd_gate.py"

_REFERENCE_CSV = FLYDSL_DIR / "tests" / "data" / "sdpa_bwd_reference.csv"

# One kernel argument is its pointer (8 bytes, `global_buffer`) or a by-value scalar.
_ARG_KINDS = {
    "ptr": ("global_buffer", 8),
    "i32": ("by_value", 4),
    "f32": ("by_value", 4),
    "i64": ("by_value", 8),
}


def _signature(params: tuple[tuple[str, str], ...]) -> tuple[tuple, tuple]:
    """The (kind, size, offset) layout and the argument names of a parameter list."""
    layout, names, offset = [], [], 0
    for name, kind in params:
        value_kind, size = _ARG_KINDS[kind]
        offset = (offset + size - 1) // size * size
        layout.append((value_kind, size, offset))
        names.append(name)
        offset += size
    return tuple(layout), tuple(names)


# The kernels' own parameter lists, in order: the `@flyc.kernel` signatures under
# `kernels_src/kernels/attention_bwd_cdna/`. The prep objects with `sink=1` are the
# `fmha_bwd_prep_sink_gfx950_kernel`, which adds `sink` and `sinkterm`. The native
# dispatch marshals by position, so a parameter list that changes is a change of the
# declaration here, of the dispatch and of the descriptors together.
#
# Each kernel addresses its tensors through per-tensor bases: after the `seqinfo` arguments come
# `mul_Q` and `mul_K` (Q and K take their INT32 `[B+1]` offsets from `seqinfo_q1` / `seqinfo_k1`),
# then an `off_t` (INT32 pointer) and `mul_t` (i64) pair for each other tensor the kernel addresses,
# in the order V, O, dO, dQ, dK, dV. A dense tensor binds a null pointer and multiplier 0. The prep
# and merged kernels, which read the caller's Stats, then take `off_Stats`, `mul_Stats` and its
# `stride_stats_{batch,head,token}`; the split dK/dV and dQ read the Delta / LSE' workspace only.
_PARAMS: dict[str, tuple[tuple[str, str], ...]] = {
    "prep": (
        ("O", "ptr"),
        ("DO", "ptr"),
        ("LSE", "ptr"),
        ("LSE_ws", "ptr"),
        ("Delta", "ptr"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("off_O", "ptr"),
        ("mul_O", "i64"),
        ("off_DO", "ptr"),
        ("mul_DO", "i64"),
        ("off_Stats", "ptr"),
        ("mul_Stats", "i64"),
        ("stride_stats_batch", "i64"),
        ("stride_stats_head", "i64"),
        ("stride_stats_token", "i64"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("num_head_q", "i32"),
        ("hdim_vo", "i32"),
        ("stride_o_batch", "i64"),
        ("stride_o_head", "i64"),
        ("stride_o_seq", "i64"),
        ("stride_do_batch", "i64"),
        ("stride_do_head", "i64"),
        ("stride_do_seq", "i64"),
    ),
    "prep_sink": (
        ("O", "ptr"),
        ("DO", "ptr"),
        ("LSE", "ptr"),
        ("LSE_ws", "ptr"),
        ("Delta", "ptr"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("off_O", "ptr"),
        ("mul_O", "i64"),
        ("off_DO", "ptr"),
        ("mul_DO", "i64"),
        ("off_Stats", "ptr"),
        ("mul_Stats", "i64"),
        ("stride_stats_batch", "i64"),
        ("stride_stats_head", "i64"),
        ("stride_stats_token", "i64"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("num_head_q", "i32"),
        ("hdim_vo", "i32"),
        ("stride_o_batch", "i64"),
        ("stride_o_head", "i64"),
        ("stride_o_seq", "i64"),
        ("stride_do_batch", "i64"),
        ("stride_do_head", "i64"),
        ("stride_do_seq", "i64"),
        ("sink", "ptr"),
        ("sinkterm", "ptr"),
    ),
    "dbias_reduce": (
        ("DB", "ptr"),
        ("DBias", "ptr"),
        ("num_batch", "i32"),
        ("num_head", "i32"),
        ("seqlen_q", "i32"),
        ("seqlen_k", "i32"),
        ("reduce_batch", "i32"),
        ("reduce_head", "i32"),
        ("stride_ws_batch", "i64"),
        ("stride_ws_head", "i64"),
        ("stride_ws_seq", "i64"),
        ("stride_out_batch", "i64"),
        ("stride_out_head", "i64"),
        ("stride_out_seq", "i64"),
    ),
    "dsink_reduce": (
        ("SinkTerm", "ptr"),
        ("DSink", "ptr"),
        ("batch_size", "i32"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("num_head_q", "i32"),
    ),
    "dkdv": (
        ("Q", "ptr"),
        ("K", "ptr"),
        ("V", "ptr"),
        ("B", "ptr"),
        ("DO", "ptr"),
        ("DK", "ptr"),
        ("DV", "ptr"),
        ("LSE", "ptr"),
        ("Delta", "ptr"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("seqinfo_k0", "ptr"),
        ("seqinfo_k1", "ptr"),
        ("mul_Q", "i64"),
        ("mul_K", "i64"),
        ("off_V", "ptr"),
        ("mul_V", "i64"),
        ("off_DO", "ptr"),
        ("mul_DO", "i64"),
        ("off_DK", "ptr"),
        ("mul_DK", "i64"),
        ("off_DV", "ptr"),
        ("mul_DV", "i64"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("max_seqlen_k", "i32"),
        ("window_left", "i32"),
        ("window_right", "i32"),
        ("philox_seed_ptr", "ptr"),
        ("philox_offset1", "ptr"),
        ("philox_offset2", "i64"),
        ("idropout_p", "i32"),
        ("dropout_scale", "f32"),
        ("num_head_q", "i32"),
        ("num_head_k", "i32"),
        ("hdim_qk", "i32"),
        ("hdim_vo", "i32"),
        ("sm_scale", "f32"),
        ("stride_q_batch", "i64"),
        ("stride_q_head", "i64"),
        ("stride_q_seq", "i64"),
        ("stride_k_batch", "i64"),
        ("stride_k_head", "i64"),
        ("stride_k_seq", "i64"),
        ("stride_v_batch", "i64"),
        ("stride_v_head", "i64"),
        ("stride_v_seq", "i64"),
        ("stride_do_batch", "i64"),
        ("stride_do_head", "i64"),
        ("stride_do_seq", "i64"),
        ("stride_dk_batch", "i64"),
        ("stride_dk_head", "i64"),
        ("stride_dk_seq", "i64"),
        ("stride_dv_batch", "i64"),
        ("stride_dv_head", "i64"),
        ("stride_dv_seq", "i64"),
        ("stride_b_batch", "i64"),
        ("stride_b_head", "i64"),
        ("stride_b_seq_q", "i64"),
        ("rt_flags", "i32"),
    ),
    "dq": (
        ("Q", "ptr"),
        ("K", "ptr"),
        ("V", "ptr"),
        ("B", "ptr"),
        ("DO", "ptr"),
        ("DQ", "ptr"),
        ("DB", "ptr"),
        ("LSE", "ptr"),
        ("Delta", "ptr"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("seqinfo_k0", "ptr"),
        ("seqinfo_k1", "ptr"),
        ("mul_Q", "i64"),
        ("mul_K", "i64"),
        ("off_V", "ptr"),
        ("mul_V", "i64"),
        ("off_DO", "ptr"),
        ("mul_DO", "i64"),
        ("off_DQ", "ptr"),
        ("mul_DQ", "i64"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("max_seqlen_k", "i32"),
        ("window_left", "i32"),
        ("window_right", "i32"),
        ("philox_seed_ptr", "ptr"),
        ("philox_offset1", "ptr"),
        ("philox_offset2", "i64"),
        ("idropout_p", "i32"),
        ("dropout_scale", "f32"),
        ("num_head_q", "i32"),
        ("num_head_k", "i32"),
        ("hdim_qk", "i32"),
        ("hdim_vo", "i32"),
        ("sm_scale", "f32"),
        ("stride_q_batch", "i64"),
        ("stride_q_head", "i64"),
        ("stride_q_seq", "i64"),
        ("stride_k_batch", "i64"),
        ("stride_k_head", "i64"),
        ("stride_k_seq", "i64"),
        ("stride_v_batch", "i64"),
        ("stride_v_head", "i64"),
        ("stride_v_seq", "i64"),
        ("stride_do_batch", "i64"),
        ("stride_do_head", "i64"),
        ("stride_do_seq", "i64"),
        ("stride_dq_batch", "i64"),
        ("stride_dq_head", "i64"),
        ("stride_dq_seq", "i64"),
        ("stride_b_batch", "i64"),
        ("stride_b_head", "i64"),
        ("stride_b_seq_q", "i64"),
        ("stride_db_batch", "i64"),
        ("stride_db_head", "i64"),
        ("stride_db_seq_q", "i64"),
        ("rt_flags", "i32"),
    ),
    "merged": (
        ("Q", "ptr"),
        ("K", "ptr"),
        ("V", "ptr"),
        ("B", "ptr"),
        ("O", "ptr"),
        ("DO", "ptr"),
        ("DK", "ptr"),
        ("DV", "ptr"),
        ("DQ", "ptr"),
        ("DB", "ptr"),
        ("LSE", "ptr"),
        ("batch_size", "i32"),
        ("seqinfo_q0", "ptr"),
        ("seqinfo_q1", "ptr"),
        ("seqinfo_k0", "ptr"),
        ("seqinfo_k1", "ptr"),
        ("mul_Q", "i64"),
        ("mul_K", "i64"),
        ("off_V", "ptr"),
        ("mul_V", "i64"),
        ("off_O", "ptr"),
        ("mul_O", "i64"),
        ("off_DO", "ptr"),
        ("mul_DO", "i64"),
        ("off_DQ", "ptr"),
        ("mul_DQ", "i64"),
        ("off_DK", "ptr"),
        ("mul_DK", "i64"),
        ("off_DV", "ptr"),
        ("mul_DV", "i64"),
        ("off_Stats", "ptr"),
        ("mul_Stats", "i64"),
        ("stride_stats_batch", "i64"),
        ("stride_stats_head", "i64"),
        ("stride_stats_token", "i64"),
        ("varlen_bits", "i32"),
        ("num_seqlens", "i32"),
        ("max_seqlen_q", "i32"),
        ("max_seqlen_k", "i32"),
        ("window_left", "i32"),
        ("window_right", "i32"),
        ("philox_seed_ptr", "ptr"),
        ("philox_offset1", "ptr"),
        ("philox_offset2", "i64"),
        ("idropout_p", "i32"),
        ("dropout_scale", "f32"),
        ("num_head_q", "i32"),
        ("num_head_k", "i32"),
        ("hdim_qk", "i32"),
        ("hdim_vo", "i32"),
        ("sm_scale", "f32"),
        ("stride_q_batch", "i64"),
        ("stride_q_head", "i64"),
        ("stride_q_seq", "i64"),
        ("stride_k_batch", "i64"),
        ("stride_k_head", "i64"),
        ("stride_k_seq", "i64"),
        ("stride_v_batch", "i64"),
        ("stride_v_head", "i64"),
        ("stride_v_seq", "i64"),
        ("stride_o_batch", "i64"),
        ("stride_o_head", "i64"),
        ("stride_o_seq", "i64"),
        ("stride_do_batch", "i64"),
        ("stride_do_head", "i64"),
        ("stride_do_seq", "i64"),
        ("stride_dk_batch", "i64"),
        ("stride_dk_head", "i64"),
        ("stride_dk_seq", "i64"),
        ("stride_dv_batch", "i64"),
        ("stride_dv_head", "i64"),
        ("stride_dv_seq", "i64"),
        ("stride_dq_batch", "i64"),
        ("stride_dq_head", "i64"),
        ("stride_dq_seq", "i64"),
        ("stride_b_batch", "i64"),
        ("stride_b_head", "i64"),
        ("stride_b_seq_q", "i64"),
        ("stride_db_batch", "i64"),
        ("stride_db_head", "i64"),
        ("stride_db_seq_q", "i64"),
        ("rt_flags", "i32"),
    ),
}


def _with_num_head_v(
    params: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """@p params with the V head count after ``num_head_k``: it fills the 4-byte hole before the first i64 stride, so the kernarg size is unchanged."""
    at = params.index(("num_head_k", "i32")) + 1
    return (*params[:at], ("num_head_v", "i32"), *params[at:])


# The value-head split objects (``u2``: Hk != Hv) take ``num_head_v``: ``dkdv_u2`` for ``u2=dk`` and ``u2=dv``, ``dq_u2`` for ``u2=dq``.
_PARAMS["dkdv_u2"] = _with_num_head_v(_PARAMS["dkdv"])
_PARAMS["dq_u2"] = _with_num_head_v(_PARAMS["dq"])
_PARAMS["dkdv_split_q"] = _PARAMS["dkdv"] + (
    ("num_splits", "i32"),
    ("stride_dk_split", "i64"),
    ("stride_dv_split", "i64"),
)
_PARAMS["dkdv_u2_split_q"] = _with_num_head_v(_PARAMS["dkdv_split_q"])
_PARAMS["dq_split_kv"] = _PARAMS["dq"] + (
    ("num_splits", "i32"),
    ("stride_dq_split", "i64"),
)
_PARAMS["dkdv_split_reduce"] = (
    ("WS", "ptr"),
    ("OUT", "ptr"),
    ("num_splits", "i32"),
    ("num_batch", "i32"),
    ("num_head", "i32"),
    ("seqlen", "i32"),
    ("hdim", "i32"),
    ("stride_ws_split", "i64"),
    ("stride_ws_batch", "i64"),
    ("stride_ws_head", "i64"),
    ("stride_ws_seq", "i64"),
    ("stride_out_batch", "i64"),
    ("stride_out_head", "i64"),
    ("stride_out_seq", "i64"),
    ("seqinfo_0", "ptr"),
    ("seqinfo_1", "ptr"),
    ("varlen_bits", "i32"),
    ("off_out", "ptr"),
    ("mul_out", "i64"),
)

# Threads per workgroup. The prep and reduce kernels fix it; the dK/dV, dQ and merged
# kernels run `num_waves * 64`, which the policy resolves unless the Spec sets it.
_FIXED_BLOCK = {"prep": 256, "dbias_reduce": 256, "dsink_reduce": 256}

# Launch grid, as the launchers' `.launch(grid=...)` compute it (`seqs` is `num_seqlens`
# when non-zero, else the batch size):
#   prep          (ceil(max_seqlen_q / rows_per_block), num_head_q, seqs)
#   dkdv          (num_head_k, ceil(max_seqlen_k / BLOCK_KV), seqs)   (dV-only, ``u2=dv``: num_head_v in x)
#   dq            (num_head_q, ceil(max_seqlen_q / BLOCK_M), seqs)
#   merged        (seqs * (num_head_k * kv_blocks + num_head_q * q_blocks), 1, 1)
#   dbias_reduce  (blocks over the plane, planes, 1)
#   dsink_reduce  (num_head_q, 1, 1)
_GRID_RULE = {
    "prep": "qblocks_by_heads_by_seqs",
    "dkdv": "kheads_by_kvblocks_by_seqs",
    "dq": "qheads_by_qblocks_by_seqs",
    "merged": "linear_roles",
    "dbias_reduce": "blocks_by_planes",
    "dsink_reduce": "heads",
}


# The dV-only object (``u2=dv``) runs one workgroup column per V head.
_GRID_RULE_DVONLY = "vheads_by_kvblocks_by_seqs"


def grid_rule_of(spec: Spec) -> str:
    """The launch grid spelling of @p spec's object (``_GRID_RULE`` of its kernel, the V-head one for the dV-only object)."""
    return (
        _GRID_RULE_DVONLY
        if spec.kernel == "dkdv" and spec.u2 == "dv"
        else _GRID_RULE[spec.kernel]
    )


def op_of(spec: Spec) -> str:
    return f"sdpa_bwd_{spec.kernel}"


def reduce_symbol_of(spec: Spec, standalone: bool = False) -> str:
    """The dBias reduce kernel the object of @p spec carries beside its own: the dB-storing ``bias`` objects of the merged and dQ kernels.

    An fp32 bias dQ object always stores dB (``store_db`` is not an fp32 knob), so it always carries the fp32 reduce; the reduce is keyed by the
    dtype of the bias (dB takes it), so a ``bias_f32`` object beside 16-bit Q carries the fp32 reduce too. With @p standalone a dQ object
    is the plain dQ kernel alone, which is the pin of a combined row (the S1 catalogue holds the standalone dQ object;
    ``sdpa_bwd_gate.pin_gate`` compares the shipped object against it): none. A merged object has no standalone form.
    """
    return (
        SDPA_BWD_REDUCE_SYMBOL[spec.bias_dtype]
        if not (standalone and spec.kernel == "dq")
        and spec.kernel in ("merged", "dq")
        and spec.cls == "bias"
        and spec.store_db != 0
        else ""
    )


def geometry_of(built: Built) -> dict:
    """The launch geometry the engine reads from a row: ``block_threads`` and ``block_kv`` (dK/dV), ``block_m`` (dQ), all three (merged).

    The resolved values: the fields replace the rows' ``-1`` knobs. The prep and reduce kernels have a fixed block; the engine derives it.
    A packed dK/dV row (``gqa_pack``) and a merged row also carry ``block_q``, the dK/dV role's resolved q tile: the packed tile the
    engine and the descriptor generator bound by ``PACK_MAX_BLOCK_Q``. A dQ row also carries ``bias_stage_resolved``: how the build loads its
    bias (``lds`` staged, ``direct``; ``na`` without a bias), which the descriptor generator turns into the KMD field of that name.
    """
    spec = built.spec
    if built.traits is not None:
        kt, qt = built.traits
        return {
            "block_threads": kt.BLOCK_SIZE,
            "block_kv": kt.BLOCK_KV,
            "block_m": qt.BLOCK_M,
            "block_q": kt.BLOCK_Q,
        }
    if spec.kernel not in ("dkdv", "dq"):
        return {}
    if spec.dtype == FP32:
        family = built.knobs.family()
        if spec.kernel == "dkdv":
            return {
                "block_threads": family.block,
                "block_kv": built.knobs.block_kv,
                "block_q": family.bq,
            }
        return {
            "block_threads": family.block,
            "block_m": family.bq,
            "bias_stage_resolved": "direct" if spec.cls == "bias" else "na",
        }
    traits = built.knobs.build_traits(built.meta)
    if spec.kernel == "dkdv":
        geometry = {
            "block_threads": traits.BLOCK_SIZE,
            "block_kv": traits.BLOCK_KV,
        }
        if spec.gqa_pack or spec.split_q:
            geometry["block_q"] = traits.BLOCK_Q
        return geometry
    return {
        "block_threads": traits.BLOCK_SIZE,
        "block_m": traits.BLOCK_M,
        "bias_stage_resolved": (
            ("lds" if traits.BIAS_STAGE == "lds" else "direct")
            if spec.cls == "bias"
            else "na"
        ),
    }


def hdv_of(kernel: str, tile: int, dtype: str | None = None) -> int:
    """dQ meta carries head_dim_v = the rung below the tile on the dtype's ladder; dK/dV ignores it."""
    return rung_below(tile, dtype) if (kernel == "dq" and tile >= 64) else 0


def floor_value(spec: Spec):
    if spec.floor == "g1":
        return None
    if spec.floor == "tail":
        return rung_below(spec.tile, spec.dtype, spec.arch)
    return int(spec.floor)


@dataclass
class Built:
    spec: Spec
    jf: object
    module: object
    meta: object
    knobs: object
    hints: dict
    traits: object = None  # the merged launcher's (dK/dV, dQ) role traits


def _single_jit(launch):
    """The one JitFunction a module's launcher closes over."""
    from flydsl.compiler.jit_function import JitFunction  # noqa: PLC0415

    jfs = [
        c.cell_contents
        for c in (launch.__closure__ or ())
        if isinstance(c.cell_contents, JitFunction)
    ]
    assert len(jfs) == 1, f"{len(jfs)} JitFunctions"
    return jfs[0]


def _hints_of(mod, spec: Spec) -> dict:
    if not spec.hints:
        return {}
    out = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in mod._COMPILE_HINTS.items()
    }
    if (
        spec.arch == "gfx950"
        and spec.dtype in ("bf16", "f16")
        and spec.tile == 512
        and not spec.padded
    ):
        if spec.kernel == "dq" and not reduce_symbol_of(spec) and spec.cls != "causal":
            out.setdefault("llvm_options", {})[
                "amdgpu-sched-strategy"
            ] = "iterative-ilp"
        elif spec.kernel == "dkdv":
            out.setdefault("llvm_options", {})["enable-post-misched"] = True
    if (
        spec.arch in ("gfx950", "gfx942", "gfx90a")
        and spec.dtype == FP32
        and (
            (
                spec.kernel == "dkdv"
                and (
                    spec.tile == 256
                    or (spec.tile == 128 and spec.arch in ("gfx942", "gfx90a"))
                )
            )
            or (spec.kernel == "dq" and spec.tile == 256 and not reduce_symbol_of(spec))
        )
    ):
        out.setdefault("llvm_options", {})["amdgpu-sched-strategy"] = "iterative-minreg"
    return out


def _pin_dkdv(spec, mk, meta):
    """dK/dV knobs: the policy resolves what the Spec leaves unset. `num_waves` / `block_q` pin the four-field geometry set,
    so the rest of it (BLOCK_KV = mfma_rows * num_waves / shards, granule, waves_per_eu) is taken from the policy resolution
    of the same Spec without them."""
    kn = spec.knobs
    plain = {k: v for k, v in kn.items() if k not in ("num_waves", "block_q")}
    plain = {
        **plain,
        **(
            {"tight_registers": bool(plain["tight_registers"])}
            if "tight_registers" in plain
            else {}
        ),
    }
    if spec.dtype == FP32:
        # The fp32 table fixes schedule, waves and the derived set per (tile, geometry): the only pin is the geometry (`block_q`).
        return mk(
            **plain, **({"block_q": kn["block_q"]} if "block_q" in kn else {})
        ).resolve(meta)
    knobs = mk(**plain).resolve(meta)
    if "num_waves" not in kn and "block_q" not in kn:
        return knobs
    nw = kn.get("num_waves", knobs.num_waves)
    shards, rows = knobs.dkv_shards, knobs.mfma_rows
    if nw % shards:
        raise ValueError(f"num_waves {nw} is not a multiple of dkv_shards {shards}")
    return mk(
        **{
            **plain,
            "num_waves": nw,
            "block_q": kn.get("block_q", knobs.block_q),
            "block_kv": rows * (nw // shards),
            "head_dim_granule": knobs.head_dim_granule,
            "dkv_shards": shards,
            "mfma_rows": rows,
            "waves_per_eu": knobs.waves_per_eu,
        }
    ).resolve(meta)


def _pin_dq(spec, mk, meta):
    """dQ knobs: as `_pin_dkdv`; `num_waves` / `block_m` / `block_n` pin the four-field set with `head_dim_granule`."""
    kn = spec.knobs
    plain = {
        k: v
        for k, v in kn.items()
        if k not in ("num_waves", "block_m", "block_n", "store_db", "bias_stage")
    }
    if spec.dtype == FP32:
        # The fp32 table fixes waves and the derived set per (tile, geometry): the only pin is the geometry (`block_m`).
        return mk(
            **plain, **({"block_m": kn["block_m"]} if "block_m" in kn else {})
        ).resolve(meta)
    knobs = mk(**plain).resolve(meta)
    if not any(k in kn for k in ("num_waves", "block_m", "block_n")):
        return knobs
    nw = kn.get("num_waves", knobs.num_waves)
    return mk(
        **{
            **plain,
            "num_waves": nw,
            "block_m": kn.get("block_m", knobs.block_m),
            "block_n": kn.get("block_n", knobs.block_n),
            "head_dim_granule": knobs.head_dim_granule,
            "mfma_rows": knobs.mfma_rows,
            "waves_per_eu": knobs.waves_per_eu,
        }
    ).resolve(meta)


def _family(spec: Spec, kernel: str):
    """(module, builder) of @p kernel's family for the spec's dtype: ``fmha_bwd_<kernel>_gfx950`` for 16-bit, ``fmha_bwd_<kernel>_f32_gfx950`` for fp32.

    Static imports only: the inputs digest follows import statements.
    """
    if spec.dtype == FP32:
        if kernel == "prep":
            from kernels.attention_bwd_cdna import fmha_bwd_prep_f32_gfx950 as mod

            return mod, mod.build_fmha_bwd_prep_f32_gfx950_module_primary
        if kernel == "dkdv":
            from kernels.attention_bwd_cdna import fmha_bwd_dkdv_f32_gfx950 as mod

            return mod, mod.build_fmha_bwd_dkdv_f32_gfx950_module_primary
        if kernel == "dq":
            from kernels.attention_bwd_cdna import fmha_bwd_dq_f32_gfx950 as mod

            return mod, mod.build_fmha_bwd_dq_f32_gfx950_module_primary
        from kernels.attention_bwd_cdna import fmha_bwd_dbias_reduce_f32_gfx950 as mod

        return mod, mod.build_fmha_bwd_dbias_reduce_f32_gfx950_module_primary
    if kernel == "prep":
        from kernels.attention_bwd_cdna import fmha_bwd_prep_gfx950 as mod

        return mod, mod.build_fmha_bwd_prep_gfx950_module_primary
    if kernel == "dkdv":
        from kernels.attention_bwd_cdna import fmha_bwd_dkdv_gfx950 as mod

        return mod, mod.build_fmha_bwd_dkdv_gfx950_module_primary
    if kernel == "dq":
        from kernels.attention_bwd_cdna import fmha_bwd_dq_gfx950 as mod

        return mod, mod.build_fmha_bwd_dq_gfx950_module_primary
    from kernels.attention_bwd_cdna import fmha_bwd_dbias_reduce_gfx950 as mod

    return mod, mod.build_fmha_bwd_dbias_reduce_gfx950_module_primary


def _tuning(spec: Spec, kernel: str):
    """(tuning module, input-metadata class) of the dK/dV or dQ family (the same exported names for both dtypes)."""
    if spec.dtype == FP32:
        if kernel == "dkdv":
            from kernels.attention_bwd_cdna import (
                fmha_tuning_bwd_dkdv_f32_gfx950 as tuning,
            )

            return tuning, tuning.BwdDkDvInputMetadata
        from kernels.attention_bwd_cdna import fmha_tuning_bwd_dq_f32_gfx950 as tuning

        return tuning, tuning.FmhaInputMetadata
    if kernel == "dkdv":
        from kernels.attention_bwd_cdna import fmha_tuning_bwd_dkdv_gfx950 as tuning

        return tuning, tuning.BwdDkDvInputMetadata
    from kernels.attention_bwd_cdna import fmha_tuning_bwd_dq_gfx950 as tuning
    from kernels.attention_bwd_cdna.fmha_tuning_gfx950 import FmhaInputMetadata

    return tuning, FmhaInputMetadata


# fp32 stage-1 dQ objects that are not built: SGPR spill to scratch after 5 repair rounds; the block_m=32 twin serves them.
FP32_DQ_REFUSED = frozenset(
    f"dq,fp32,128,bias,bk,0,1,{floor},96,1;block_m=16;block_n=16"
    for floor in ("tail", "g1")
)


def build(spec: Spec, standalone: bool = False) -> Built:
    """A fresh launcher for @p spec; nothing is compiled yet. With @p standalone a combined dQ row builds without its reduce kernel (see ``reduce_symbol_of``)."""
    if spec.key() in FP32_DQ_REFUSED:
        raise NotImplementedError(
            f"{spec.key()} is not built: SGPR spill to scratch after 5 repair rounds; served by the block_m=32 twin"
        )
    if spec.kernel == "prep":
        mod, builder = _family(spec, "prep")
        launch = builder(
            spec.dtype,
            spec.tile,
            bool(spec.padded),
            **({"sink": True} if spec.sink else {}),
            **({"vec_tail": True} if spec.vec_tail else {}),
        )
        return Built(spec, _single_jit(launch), mod, None, None, _hints_of(mod, spec))
    if spec.kernel == "dbias_reduce":
        mod, builder = _family(spec, "dbias_reduce")
        launch = builder(spec.dtype)
        return Built(
            spec, _single_jit(launch), mod, None, None, dict(mod._COMPILE_HINTS)
        )
    if spec.kernel == "dsink_reduce":
        from kernels.attention_bwd_cdna import (
            fmha_bwd_dsink_reduce_gfx950 as mod,
        )  # noqa: PLC0415

        launch = mod.build_fmha_bwd_dsink_reduce_gfx950_module_primary(spec.dtype)
        return Built(
            spec, _single_jit(launch), mod, None, None, dict(mod._COMPILE_HINTS)
        )
    if spec.kernel == "merged":
        return _build_merged(spec)
    cz = {"plain": 0, "causal": 3, "bias": 0}[spec.cls]
    bias = spec.cls == "bias"
    hdv = spec.hdv or spec.tile
    fl = floor_value(spec)
    extra = {}
    if spec.kernel == "dkdv":
        mod, builder = _family(spec, "dkdv")
        tuning, metadata = _tuning(spec, "dkdv")
        meta = metadata(
            num_heads=1,
            head_dim=spec.tile,
            head_dim_v=hdv,
            causal=cz != 0,
            window=cz != 0,
            dtype_str=spec.dtype,
            bias=bias,
            dropout=bool(spec.dropout),
        )
        kw = dict(
            block_dmodel=spec.tile,
            block_dmodel_v=spec.tile,
            padded_head=bool(spec.padded),
            strides_constexpr=False,
        )
        if fl is not None:
            kw["hdim_qk_floor"] = fl
        knobs = _pin_dkdv(
            spec, lambda **o: tuning.bwd_dkdv_knobs(spec.arch, **kw, **o), meta
        )
    else:
        mod, builder = _family(spec, "dq")
        tuning, metadata = _tuning(spec, "dq")
        meta = metadata(
            num_heads=1,
            head_dim=spec.tile,
            head_dim_v=hdv,
            causal=cz != 0,
            window=cz != 0,
            dtype_str=spec.dtype,
            bias=bias,
            dropout=bool(spec.dropout),
        )
        kw = dict(
            block_dmodel=spec.tile,
            padded_head=bool(spec.padded),
            paged=False,
            num_kv_splits=1,
            store_db=bias and spec.store_db is None,
        )
        if spec.bias_stage is not None:
            kw["bias_stage"] = spec.bias_stage
        if fl is not None:
            kw["hdim_qk_floor"] = fl
        knobs = _pin_dq(
            spec, lambda **o: tuning.bwd_dq_knobs(spec.arch, **kw, **o), meta
        )
        extra = {"dbias_reduce": bool(reduce_symbol_of(spec, standalone))}
    rt = ("dropout",) if spec.dform == "rt" else ()
    launch = builder(meta, knobs, runtime_axes=rt, **extra)
    return Built(spec, _single_jit(launch), mod, meta, knobs, _hints_of(mod, spec))


def _build_merged(spec: Spec) -> Built:
    """The merged object: the dK/dV and dQ roles each resolved as their standalone Spec would be (policy defaults, plus the merged Spec's
    ``num_waves`` / ``mfma_rows`` / ``dkv_shards`` on the dK/dV role), except that the dQ role takes the dK/dV role's wave count (one
    workgroup size): BLOCK_M = 32 * num_waves, BLOCK_N and the rest from the dQ policy.
    Per-tile role pins are defaults that apply only when the merged Spec does not set the knob: tile 224 dK/dV ``mfma_rows=16`` (the stock
    role spills); tile 256 dQ ``mfma_rows=32, block_n=64`` (the stock geometry is not addressable). An explicit Spec knob wins over the pin.
    A dB-storing ``bias`` object (``reduce_symbol_of``) also launches the dBias reduce kernel; a ``store_db=0`` bias row builds the dQ role without the dB store and no reduce.
    """
    from kernels.attention_bwd_cdna import (
        fmha_bwd_merged_gfx950 as mod,
    )  # noqa: PLC0415

    common = dict(
        dtype=spec.dtype,
        tile=spec.tile,
        cls=spec.cls,
        dform=spec.dform,
        dropout=spec.dropout,
        padded=spec.padded,
        floor=spec.floor,
        hints=spec.hints,
    )
    grid = {
        k: v
        for k, v in spec.knobs.items()
        if k in ("num_waves", "mfma_rows", "dkv_shards")
    }
    if spec.tile == 224:
        grid.setdefault("mfma_rows", 16)
    bd = build(
        Spec(
            "dkdv",
            hdv=0,
            **grid,
            **({"gqa_pack": 1} if spec.gqa_pack else {}),
            **common,
        )
    )
    nw = bd.knobs.num_waves
    bq0 = build(Spec("dq", hdv=hdv_of("dq", spec.tile), **common))
    dq_pin = (
        {"mfma_rows": 32, "block_n": 64}
        if spec.tile == 256
        else {"block_n": bq0.knobs.block_n}
    )
    bq = build(
        Spec(
            "dq",
            hdv=hdv_of("dq", spec.tile),
            num_waves=nw,
            block_m=32 * nw,
            **dq_pin,
            **({"store_db": 0} if spec.store_db == 0 else {}),
            **common,
        )
    )
    launch = mod.build_fmha_bwd_merged_gfx950_module_primary(
        bd.meta,
        bd.knobs,
        bq.meta,
        bq.knobs,
        spec.role_order or "concat",
        dbias_reduce=bool(reduce_symbol_of(spec)),
    )
    hints = _hints_of(mod, spec)
    if spec.arch == "gfx950":
        sched = (
            "iterative-ilp"
            if (spec.tile == 256 and not reduce_symbol_of(spec))
            else "max-ilp" if (spec.tile == 64 and spec.cls == "plain") else None
        )
        if sched is not None:
            hints = dict(hints)
            hints["llvm_options"] = {
                **dict(hints.get("llvm_options") or {}),
                "amdgpu-sched-strategy": sched,
            }
    return Built(
        spec,
        launch.jit,
        mod,
        (bd.meta, bq.meta),
        (bd.knobs, bq.knobs),
        hints,
        launch.traits,
    )


def alignment_for(name):
    if name in {
        "Q",
        "K",
        "V",
        "Bias",
        "O",
        "DO",
        "DK",
        "DV",
        "DQ",
        "DB",
        "DBias",
        "LSE",
        "Delta",
        "seqinfo_q0",
        "seqinfo_q1",
        "seqinfo_k0",
        "seqinfo_k1",
        "off_V",
        "off_O",
        "off_DO",
        "off_DQ",
        "off_DK",
        "off_DV",
        "off_Stats",
    }:
        return 16
    return None


def synth_compile_args(jf):
    """Arguments that trace @p jf: null pointers (aligned as the kernel assumes), zero scalars, the null stream."""
    import flydsl.compiler as flyc  # noqa: PLC0415
    import flydsl.expr as fx  # noqa: PLC0415
    from flydsl.compiler.jit_argument import resolve_signature  # noqa: PLC0415

    args = []
    for p in resolve_signature(jf.func).parameters.values():
        n = getattr(p.annotation, "__name__", str(p.annotation))
        if n == "Pointer":
            args.append(
                flyc.from_c_void_p(fx.Uint8, 0, assumed_align=alignment_for(p.name))
            )
        elif n in ("Int32", "Int64"):
            args.append(0)
        elif n == "Float32":
            args.append(0.0)
        elif n == "Stream":
            args.append(fx.Stream(None))
        else:
            raise NotImplementedError(f"annotation {n} for {p.name}")
    return args


def hints_ctx(built: Built):
    """The module's compile hints, applied as its own launcher applies them."""
    from flydsl.compiler.kernel_function import CompilationContext  # noqa: PLC0415

    return (
        CompilationContext.compile_hints(built.hints)
        if built.hints
        else contextlib.nullcontext()
    )


@dataclass
class Outcome:
    """One spec's build: its status, the object, why it failed, and the gates of the object."""

    status: str
    blob: bytes | None = None
    detail: str = ""
    gate: dict | None = None
    geometry: dict | None = (
        None  # the merged launch geometry, known once the launcher is built
    )
    attempts: int = (
        1  # builds made: a combined row whose gate is red is rebuilt in a fresh process
    )


@contextlib.contextmanager
def _stderr_to(path: Path):
    """Redirect file descriptor 2 to @p path: LLVM prints its pass dumps there, not through ``sys.stderr``."""
    sys.stderr.flush()
    saved = os.dup(2)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        os.dup2(fd, 2)
        os.close(fd)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


_print_after_set = False


def _print_after_greedy() -> None:
    """Ask LLVM for the MIR after the greedy register allocator, once per process."""
    global _print_after_set
    if not _print_after_set:
        from flydsl.compiler.llvm_options import _get_fly_module  # noqa: PLC0415

        _get_fly_module().set_llvm_option_str("print-after", "greedy")
        _print_after_set = True


def _run_gate(
    obj: Path,
    greedy: Path | None,
    spec: Spec,
    reduce_symbol: str = "",
    reference_dir: Path | None = None,
    reference_csv: Path = _REFERENCE_CSV,
    scan_only: bool = False,
) -> dict:
    """The gates of the object file @p obj, scanned with the dump of the compile that produced it (none: @p obj is a stored pin, R-MIR is not scanned).

    With a @p reduce_symbol and a @p reference_dir, the pins are the objects there, checked against the rows of @p reference_csv.
    With @p scan_only the result is the R-MIR scan alone (an object of a generic arch, ``sdpa_bwd_gate.py --scan-only``).
    """
    command = [
        sys.executable,
        str(_GATE_TOOL),
        "--hsaco",
        str(obj),
        "--spec",
        spec.key(),
    ]
    if scan_only:
        command += ["--scan-only"]
    command += ["--greedy-dump", str(greedy)] if greedy is not None else ["--pin"]
    if reduce_symbol:
        command += ["--reduce-symbol", reduce_symbol]
        if reference_dir is not None:
            command += ["--reference-dir", str(reference_dir)]
    if reference_csv is not None:
        command += ["--reference-csv", str(reference_csv)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise GeneratorError(f"gate: {done.stderr.strip()}")
    gate = json.loads(done.stdout)
    if gate["object_sha256"] != sha256(obj.read_bytes()):
        raise GeneratorError("gate: scanned an object other than the delivered one")
    return gate


def _gate_reference(
    spec: Spec,
    reference_dir: Path,
    reference_csv: Path,
    fp32_reduce_dir: Path | None,
    work: Path,
) -> tuple[Path, Path]:
    """The (directory, CSV) the per-kernel gate of a combined @p spec reads its pins from.

    An fp32 combined object's reduce kernel is compiled under the dQ module's LLVM options, so it is gated against a standalone fp32 reduce
    built under the same options (``_fp32_reduce_reference``) in place of the standalone fp32 reduce pin: a directory under @p work that
    holds the dQ pin and that reduce object, and a CSV with their two rows. Every other combined object is gated against @p reference_dir.
    """
    if spec.dtype != FP32:
        return reference_dir, reference_csv
    reference_dir = reference_dir.resolve()  # the overlay symlinks into it
    if fp32_reduce_dir is None:
        raise GeneratorError(f"{spec.key()}: no fp32 reduce reference was built")
    reduce_spec = dbias_reduce_spec(FP32)
    overlay = work / "gate-reference"
    overlay.mkdir()
    (overlay / f"{spec.hash()}.hsaco").symlink_to(
        reference_dir / f"{spec.hash()}.hsaco"
    )
    blob = (fp32_reduce_dir / "reduce.hsaco").read_bytes()
    (overlay / f"{reduce_spec.hash()}.hsaco").write_bytes(blob)
    resources = json.loads((fp32_reduce_dir / "reduce.json").read_text())
    with reference_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or ())
        rows = [row for row in reader if row["hash"] == spec.hash()]
    rows.append(
        {
            **dict.fromkeys(columns, ""),
            **resources,
            "hash": reduce_spec.hash(),
            "spec": reduce_spec.key(),
            "sha256": sha256(blob),
        }
    )
    path = overlay / "reference.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return overlay, path


def _gate(
    blob: bytes,
    greedy: Path,
    spec: Spec,
    reference_dir: Path | None,
    reference_csv: Path,
    fp32_reduce_dir: Path | None,
    standalone: bool = False,
) -> dict:
    """The gates of @p blob, scanned with the dump of the compile that produced it."""
    obj = greedy.with_name("obj.hsaco")
    obj.write_bytes(blob)
    reduce_symbol = reduce_symbol_of(spec, standalone)
    if reduce_symbol and reference_dir is not None:
        reference_dir, reference_csv = _gate_reference(
            spec, reference_dir, reference_csv, fp32_reduce_dir, greedy.parent
        )
    return _run_gate(obj, greedy, spec, reduce_symbol, reference_dir, reference_csv)


def _compile_all(compile_one, tasks, arch: str, label) -> list:
    """``compile_one(task)`` for every task, in order, each in a worker process of its own.

    ``_parallel.compile_all`` with one compile per worker: FlyDSL restores a scoped LLVM option to its default value, which
    LLVM reads as an explicit setting, so a reused worker would carry the previous compile's options (the fp32 dQ module's
    ``unroll-max-count``) into the next object. ``FLYDSL_GEN_JOBS`` sets the worker count; a single task, and a count of 1, still run
    in a worker: the generator process has imported ``kernels`` and cannot ``prepare`` another compile.
    """
    jobs = _parallel._jobs(len(tasks))
    print(f"compiling {len(tasks)} object(s) on {jobs} worker(s)", flush=True)
    results: list = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_parallel._prepare_worker,
        initargs=(arch,),
        max_tasks_per_child=1,
    ) as pool:
        futures = {
            pool.submit(compile_one, task): index for index, task in enumerate(tasks)
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                index = futures[future]
                try:
                    results[index] = future.result()
                except BrokenProcessPool as exc:
                    raise GeneratorError(
                        f"{label(tasks[index])}: a compile worker died ({exc}); "
                        "retry with fewer workers (FLYDSL_GEN_JOBS)"
                    ) from exc
                print(f"[{done}/{len(tasks)}] {label(tasks[index])}", flush=True)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return results


# A compile task: (spec key, spec hash, reference dir, reference CSV, fp32 reduce reference dir, hints kernel, standalone). The empty
# string is none. A non-empty hints kernel names the module of the spec's dtype whose compile hints replace the spec's own: the one
# object of ``_fp32_reduce_reference``, a standalone fp32 reduce built under the dQ module's options. A non-empty ``standalone`` builds a
# combined row as its standalone dQ object, the pin of the row (``reduce_symbol_of``).
_Task = tuple[str, str, str, str, str, str, str]


def _compile_one(task: _Task) -> Outcome:
    """Compile and gate one spec. Never raises for a build failure."""
    spec_s, _, reference, reference_csv, fp32_reduce, hints_kernel, standalone = task
    geometry = None
    try:
        spec = Spec.parse(spec_s)
        built = build(spec, bool(standalone))
        if hints_kernel:
            built.hints = _hints_of(_family(spec, hints_kernel)[0], spec)
        geometry = geometry_of(built) or None
        dump_dir = Path(tempfile.mkdtemp(prefix=f"sdpa_bwd_{spec.hash()}_"))
        try:
            # Cache mode without IR dump (FlyDSL's IR-dump mode runs the pass pipeline stage by stage and
            # changes the code generated for some fp32 dQ objects). Isolating FLYDSL_RUNTIME_CACHE_DIR per
            # compile prevents cache hits from suppressing print-after=greedy.
            os.environ.pop("FLYDSL_DUMP_IR", None)
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(dump_dir / "cache")
            greedy = dump_dir / "greedy.txt"
            import flydsl.compiler as flyc  # noqa: PLC0415

            with _stderr_to(greedy):
                _print_after_greedy()
                with hints_ctx(built):
                    cf = flyc.compile(
                        built.jf, *synth_compile_args(built.jf), compile_only=True
                    )
            blob = hsaco_from_compiled(cf, f"{spec.key()} compiled artifact")
            if blob[:4] != b"\x7fELF":
                raise GeneratorError(
                    f"{spec.key()}: the extracted object is not an ELF"
                )
            gate = (
                _gate(
                    blob,
                    greedy,
                    spec,
                    Path(reference) if reference else None,
                    Path(reference_csv) if reference_csv else _REFERENCE_CSV,
                    Path(fp32_reduce) if fp32_reduce else None,
                    bool(standalone),
                )
                if spec.arch in ("gfx950", "gfx942", "gfx90a")
                else None
            )
        finally:
            shutil.rmtree(dump_dir, ignore_errors=True)
    except HsacoExtractionError as exc:
        status = "dual_object" if _DUAL_OBJECT_MARK in str(exc) else "error"
        return Outcome(
            status, detail=" ".join(str(exc).split())[:500], geometry=geometry
        )
    except Exception as exc:  # noqa: BLE001 - reported per spec, never retried
        return Outcome(
            "error",
            detail=f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:500],
            geometry=geometry,
        )
    return Outcome("ok", blob, gate=gate, geometry=geometry)


def _fp32_reduce_reference(arch: str, out: Path) -> Path:
    """Build the standalone fp32 dBias reduce under the fp32 dQ module's compile options into @p out (``reduce.hsaco``, ``reduce.json``: its resource row).

    The reduce kernel of a combined fp32 dQ object is compiled under the dQ module's LLVM options (one set per gpu module), so its bytes and
    resource row are those of this object, not of the standalone fp32 reduce pin.
    """
    reduce_spec = dbias_reduce_spec(FP32)
    (outcome,) = _compile_all(
        _compile_one,
        [(reduce_spec.key(), reduce_spec.hash(), "", "", "", "dq", "")],
        arch,
        lambda task: f"{task[1]} (fp32 reduce under the dQ options)",
    )
    if outcome.status != "ok":
        raise GeneratorError(
            f"the fp32 reduce reference did not build: {outcome.status}: {outcome.detail}"
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "reduce.hsaco").write_bytes(outcome.blob)
    (out / "reduce.json").write_text(json.dumps(outcome.gate["resources"]))
    return out


# Builds an unpinned-build row may take (module docstring, "Nondeterministic builds"): the first, then fresh-process rebuilds while it has no object or, for a combined row, its per-kernel gate is red.
_ATTEMPTS = 3


def _unstable(spec: Spec, outcome: Outcome) -> bool:
    """A build that a rebuild may change: its dump held two objects, or it is a combined row whose per-kernel gate is red."""
    if outcome.status == "dual_object":
        return True
    return (
        bool(reduce_symbol_of(spec))
        and outcome.status == "ok"
        and (outcome.gate or {}).get("pin_gate", {}).get("verdict") == "red"
    )


def compile_specs(
    entries: list[Spec],
    arch: str,
    reference_dir: Path | None = None,
    reference_csv: Path = _REFERENCE_CSV,
    rebuild_unstable: bool = False,
    shipped_pins: frozenset[str] = frozenset(),
) -> list[Outcome]:
    """One build per spec, in order (``FLYDSL_GEN_JOBS`` workers); a dead worker raises ``GeneratorError``.

    With @p reference_dir, a combined object is gated against the pins there (rows of @p reference_csv). With @p rebuild_unstable, a row whose
    build is unstable (``_unstable``) is rebuilt in a fresh worker process, up to ``_ATTEMPTS`` builds in all; its outcome is the last.
    A row whose Spec hash is in @p shipped_pins ships the sweep's pin, not this build: it is built once and never rebuilt.
    """
    reference = str(reference_dir) if reference_dir else ""
    csv_path = str(reference_csv) if reference_dir else ""
    with tempfile.TemporaryDirectory(prefix="sdpa_bwd_fp32_reduce_") as scratch:
        fp32_reduce = ""
        if reference_dir and any(
            spec.dtype == FP32 and reduce_symbol_of(spec) for spec in entries
        ):
            fp32_reduce = str(_fp32_reduce_reference(arch, Path(scratch)))

        def tasks(specs: list[Spec]) -> list[_Task]:
            return [
                (spec.key(), spec.hash(), reference, csv_path, fp32_reduce, "", "")
                for spec in specs
            ]

        outcomes = _compile_all(_compile_one, tasks(entries), arch, lambda t: t[1])
        for attempt in range(2, _ATTEMPTS + 1):
            again = [
                i
                for i, (spec, outcome) in enumerate(zip(entries, outcomes))
                if rebuild_unstable
                and spec.hash() not in shipped_pins
                and _unstable(spec, outcome)
            ]
            if not again:
                break
            print(f"attempt {attempt}: rebuilding {len(again)} row(s)")
            rebuilt = _compile_all(
                _compile_one,
                tasks([entries[i] for i in again]),
                arch,
                lambda t: t[1],
            )
            for i, outcome in zip(again, rebuilt):
                outcome.attempts = attempt
                outcomes[i] = outcome
    return outcomes


def _max_flat_workgroup_size(blob: bytes, where: str, symbol: str) -> int:
    hkp = hkp_pack_module()
    document = hkp._metadata_document(hkp.amdgcn_object(blob, where), where)
    kernel = next(
        k
        for k in document["amdhsa.kernels"]
        if k[".symbol"].removesuffix(".kd") == symbol
    )
    return int(kernel[".max_flat_workgroup_size"])


def _params_key(spec: Spec) -> str:
    """The ``_PARAMS`` entry of @p spec's kernel: the sink twin of prep, the value-head split objects of dkdv and dq."""
    if spec.kernel == "prep" and spec.sink:
        return "prep_sink"
    if spec.kernel == "dkdv" and spec.u2 and spec.split_q:
        return "dkdv_u2_split_q"
    if spec.kernel in ("dkdv", "dq") and spec.u2:
        return f"{spec.kernel}_u2"
    if spec.kernel == "dkdv" and spec.split_q:
        return "dkdv_split_q"
    if spec.kernel == "dq" and spec.split_kv:
        return "dq_split_kv"
    return spec.kernel


def verify_u2_symbol(spec: Spec, symbol: str, where: str) -> None:
    """A value-head split object (``u2``) carries its own kernel symbol (``U2_SYMBOLS`` or ``U2_SPLIT_Q_SYMBOLS``), never the plain kernel's."""
    if spec.u2:
        want = (
            U2_SPLIT_Q_SYMBOLS[spec.arch]
            if spec.kernel == "dkdv" and spec.split_q
            else U2_SYMBOLS[spec.arch, spec.kernel]
        )
        if symbol != want:
            raise GeneratorError(
                f"{where}: a u2={spec.u2} {spec.kernel} object on {spec.arch} must define "
                f"{want!r}, found {symbol!r}"
            )


def _verify_kernel(
    blob: bytes,
    described: dict,
    params_key: str,
    wanted_threads: int | None,
    arch: str,
    where: str,
) -> int:
    """Check one kernel's arch, LDS, kernarg layout and block size against the declared ones; returns its threads per workgroup."""
    verify_arch(described, arch, where)
    verify_generic(blob, arch, where)
    if described["group_segment_fixed_size"] > LDS_LIMIT_BYTES[arch]:
        raise GeneratorError(
            f"{where}: needs {described['group_segment_fixed_size']} bytes of LDS; "
            f"{arch} allows {LDS_LIMIT_BYTES[arch]} per workgroup"
        )
    expected, _ = _signature(_PARAMS[params_key])
    if described["signature"] != expected:
        raise GeneratorError(
            f"{where}: kernarg layout is\n  {described['signature']}\nbut {params_key} is declared as\n"
            f"  {expected}\nThe kernel's parameter list changed; update _PARAMS, the native "
            "dispatch and its signature together."
        )
    size = expected[-1][2] + expected[-1][1]
    if described["kernarg_segment_size"] != size:
        raise GeneratorError(
            f"{where}: kernarg segment is {described['kernarg_segment_size']} bytes, expected {size}"
        )
    threads = _max_flat_workgroup_size(blob, where, described["symbol"])
    if wanted_threads is not None and threads != wanted_threads:
        raise GeneratorError(
            f"{where}: built for {threads} threads per workgroup, declared {wanted_threads}"
        )
    if threads % 64 or not 64 <= threads <= 1024:
        raise GeneratorError(f"{where}: {threads} threads per workgroup")
    return threads


def verify(
    blob: bytes, spec: Spec, arch: str, where: str, reduce_symbol: str = ""
) -> dict:
    """The facts of @p blob, or ``GeneratorError``: its arch, kernarg layout, LDS and block size must be the declared ones.

    With @p reduce_symbol the object holds exactly two kernels, the spec's own and the dBias reduce kernel
    of that symbol, and each is checked against its declaration; the reduce kernel's facts are under
    ``reduce``.
    """
    wanted = _FIXED_BLOCK.get(spec.kernel) or (spec.num_waves or 0) * 64 or None
    if not reduce_symbol:
        described = describe(blob, where)
        verify_u2_symbol(spec, described["symbol"], where)
        threads = _verify_kernel(
            blob, described, _params_key(spec), wanted, arch, where
        )
        return {**described, "block_threads": threads}
    found = kernel_names(blob, where)
    if len(found) != 2 or reduce_symbol not in found:
        raise GeneratorError(
            f"{where}: expected a {spec.kernel} kernel and {reduce_symbol!r}, found {found}"
        )
    main_symbol = next(name for name in found if name != reduce_symbol)
    described = describe(blob, where, main_symbol)
    reduce = describe(blob, where, reduce_symbol)
    threads = _verify_kernel(blob, described, _params_key(spec), wanted, arch, where)
    reduce_threads = _verify_kernel(
        blob,
        reduce,
        "dbias_reduce",
        _FIXED_BLOCK["dbias_reduce"],
        arch,
        f"{where} ({reduce_symbol})",
    )
    return {
        **described,
        "block_threads": threads,
        "reduce": {**reduce, "block_threads": reduce_threads},
    }


def _read_specs(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "spec" not in reader.fieldnames:
            raise GeneratorError(f"{path}: no `spec` column")
        return [row["spec"] for row in reader if row["spec"].strip()]


def _refuse(ops: set[str], arch: str) -> str | None:
    """The message refusing @p arch for any of @p ops, if one does."""
    refused = sorted(op for op in ops if arch not in _OP_ARCHES[op])
    if not refused:
        return None
    allowed = sorted({a for op in refused for a in _OP_ARCHES[op]})
    return f"{', '.join(refused)} cannot be built for {arch!r}; allowed: {', '.join(allowed)}"


def _empty_dir(path: Path) -> bool:
    return not path.exists() or not any(path.iterdir())


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--specs", required=True, type=Path, help="CSV with a `spec` column"
    )
    parser.add_argument(
        "--arch", required=True, help="GPU target; one arch per invocation"
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="empty directory for <hash>.hsaco and results.csv",
    )
    args = parser.parse_args(argv)

    try:
        spec_strings = _read_specs(args.specs)
    except (OSError, GeneratorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # One entry per distinct spec, in file order; a spec that does not parse is an `error` row.
    entries: list[tuple[str, str, Spec | None, str]] = []
    seen: set[str] = set()
    for text in spec_strings:
        try:
            spec = Spec.parse(text.strip())
        except (ValueError, TypeError) as exc:
            entries.append(("", text, None, f"{type(exc).__name__}: {exc}"[:500]))
            continue
        digest = spec.hash()
        if digest not in seen:
            seen.add(digest)
            entries.append((digest, spec.key(), spec, ""))

    # Refused before compiling.
    refusal = _refuse({op_of(s) for _, _, s, _ in entries if s is not None}, args.arch)
    if refusal:
        print(f"error: {refusal}", file=sys.stderr)
        return 1

    if not _empty_dir(args.out_dir):
        print(f"error: --out-dir {args.out_dir} is not empty", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        env.assert_flydsl_version()
        env.prepare(args.arch)
        todo = [e for e in entries if e[2] is not None]
        outcomes = compile_specs([e[2] for e in todo], args.arch)
    except (GeneratorError, env.FlydslEnvError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    by_hash = {entry[0]: outcome for entry, outcome in zip(todo, outcomes)}
    failed = False
    with (args.out_dir / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(_RESULT_COLUMNS)
        for digest, key, spec, problem in entries:
            outcome = (
                by_hash[digest]
                if spec is not None
                else Outcome("error", detail=problem)
            )
            if outcome.blob is not None:
                (args.out_dir / f"{digest}.hsaco").write_bytes(outcome.blob)
            rmir = (outcome.gate or {}).get("rmir", {})
            unscanned = outcome.status == "ok" and rmir.get("verdict") not in (
                "ok",
                "known",
            )
            if unscanned:
                print(
                    f"STOP: {digest} {key}: R-MIR {rmir.get('verdict')}"
                    + (
                        f" ({rmir.get('spill_findings')} rmRedundantSpills finding(s))"
                        if rmir.get("verdict") == "red"
                        else ""
                    ),
                    file=sys.stderr,
                )
            failed |= outcome.status == "error" or unscanned
            writer.writerow(
                (
                    digest,
                    key,
                    outcome.status,
                    sha256(outcome.blob) if outcome.blob is not None else "",
                    outcome.detail,
                    rmir.get("spill_findings", ""),
                    rmir.get("other_findings", ""),
                )
            )
    counts = {
        s: sum(1 for o in by_hash.values() if o.status == s)
        for s in ("ok", "dual_object", "error")
    }
    print(
        f"{counts} (+{sum(1 for e in entries if e[2] is None)} unparsable); results in {args.out_dir / 'results.csv'}"
    )
    return 1 if failed else 0


# The ops that ship the objects they build and stop on a row that does not build (``_stop_reasons``).
_SHIPPED_OPS = (
    "sdpa_bwd_prep",
    "sdpa_bwd_dkdv",
    "sdpa_bwd_dq",
    "sdpa_bwd_merged",
)

# Rows that ship the sweep's pin for a reason other than nondeterminism: ``tests/data/sdpa_bwd_pinned_exceptions.csv`` (hash, spec, pin_sha256, reason, evidence), append-only.
_EXCEPTIONS_CSV = FLYDSL_DIR / "tests" / "data" / "sdpa_bwd_pinned_exceptions.csv"
_PIN_REASONS = ("known-bad-fresh-build",)
# The ``pin_reason`` of a listed standalone row (``nondet.NONDETERMINISTIC_CSV``).
_NONDETERMINISTIC_REASON = "nondeterministic"
# The ``rmir_scan`` values of a reference row: a matched clean sweep scan of the pin, or a pinned exception (device screen instead).
_RMIR_SCANS = ("clean", "exception")


@dataclass(frozen=True)
class Pin:
    """The sweep's pin of a row, by its reference row: its sha256, and for a row that ships it the object's bytes and the reason.

    ``rmir_scan`` is the row's recorded R-MIR scan of the pin (``clean`` or ``exception``; empty when the reference row has none).
    """

    sha256: str
    blob: bytes | None = None
    reason: str = ""
    rmir_scan: str = ""


def _complete_source_md(
    source_md: Path, op: str, arch: str, records: list[dict]
) -> Path:
    """Complete @p source_md: the arguments the generator of @p op needs on its regenerate line, and the rows that ship the sweep's pin."""
    line = f"python -m generators.gen_{op} --arch {arch}"
    args = " --out-dir <content root>"
    if op in _SHIPPED_OPS:
        args += " --reference-dir <S1 reference dir>"
    text = source_md.read_text(encoding="utf-8")
    if text.count(f"\n{line}\n") != 1:
        raise GeneratorError(f"{source_md}: no regenerate line {line!r}")
    text = text.replace(f"\n{line}\n", f"\n{line}{args}\n")
    pinned = [r for r in records if r.get("pin_reason")]
    if pinned:
        text += (
            "\n## Pinned objects\n\n"
            "These objects are stored pins, not built with the toolchain above: the sweep's pinned bytes, or for a combined row the combined object\n"
            "of the shipped content it replaces. The rebuild of each is nondeterministic (`flydsl/tests/data/sdpa_bwd_nondeterministic.csv`) or known\n"
            "bad (`flydsl/tests/data/sdpa_bwd_pinned_exceptions.csv`). The `rebuilt_sha256` and `gates` (`pin_gate`) of an instance's `manifest.json`\n"
            "entry describe that rebuild, not the shipped bytes.\n\n"
            "| Instance | Reason | SHA256 |\n| --- | --- | --- |\n"
            + "".join(
                f"| `{r['name']}` | {r['pin_reason']}{', stored combined object' if r.get('ship') == 'combined' else ''} | `{r['sha256'][:16]}` |\n"
                for r in pinned
            )
        )
    source_md.write_text(text, encoding="utf-8")
    return source_md


def read_reference(path: Path = _REFERENCE_CSV) -> dict[str, dict]:
    """The reference rows by Spec hash."""
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["hash"]: row for row in csv.DictReader(handle)}


def read_exceptions(path: Path = _EXCEPTIONS_CSV) -> dict[str, dict]:
    """The pinned-exception rows by Spec hash."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["hash"]: row for row in csv.DictReader(handle)}
    for row in rows.values():
        if row["reason"] not in _PIN_REASONS or not row["evidence"]:
            raise GeneratorError(
                f"{path}: {row['hash']}: a reason of {_PIN_REASONS} and an evidence are required"
            )
    return rows


def read_nondeterministic(
    arch: str,
    reference: dict[str, dict],
    specs: list[Spec] | None = None,
    path: Path = nondet.NONDETERMINISTIC_CSV,
) -> dict[str, nondet.Row]:
    """The rows of the nondeterministic list for @p arch by Spec hash, checked against @p reference (``nondet.check``).

    With @p specs, only the rows of those specs are checked (a run builds one op's rows; the reference of a test holds a few).
    """
    rows = nondet.read(path, arch)
    wanted = None if specs is None else {spec.hash() for spec in specs}
    nondet.check(
        (row for row in rows.values() if wanted is None or row.hash in wanted),
        reference,
        lambda spec: family(arch, spec.dtype) == "cdna"
        and bool(reduce_symbol_of(spec)),
    )
    return rows


def read_stored_combined(
    spec: Spec, op: str, arch: str, stored_dir: Path | None
) -> bytes:
    """The combined object the shipped content of @p op records for @p spec, from the content root @p stored_dir.

    ``GeneratorError`` when there is no @p stored_dir, the manifest has no row for the spec, the object is missing, or its sha256 is not the manifest's.
    """
    if stored_dir is None:
        raise GeneratorError(
            f"{spec.key()}: a listed combined row ships its stored object and needs --stored-dir (the shipped content root)"
        )
    folder = stored_dir / op / arch
    try:
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GeneratorError(f"{folder / MANIFEST_NAME}: {exc}") from exc
    record = next(
        (r for r in manifest["instances"] if r.get("spec_hash") == spec.hash()), None
    )
    if record is None or record.get("spec") != spec.key() or not record.get("file"):
        raise GeneratorError(f"{folder}: the manifest has no object for {spec.key()}")
    path = folder / record["file"]
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise GeneratorError(f"{path}: {exc.strerror}") from exc
    if sha256(blob) != record["sha256"]:
        raise GeneratorError(f"{path} is not the object its manifest names")
    return blob


def load_pin(
    spec: Spec,
    reference_dir: Path,
    reference: dict[str, dict],
    exceptions: dict[str, dict],
    listed: dict[str, nondet.Row] | None = None,
    stored_dir: Path | None = None,
    op: str = "",
    arch: str = "",
) -> Pin:
    """The pin of @p spec, by its reference row.

    A row outside @p exceptions and the nondeterministic list @p listed is gated against its reference sha (``Pin`` without bytes).
    A standalone row of either list ships its pin: the object is read from @p reference_dir and checked against its reference row. A combined
    row of either list ships the combined object stored in the shipped content of @p op (``read_stored_combined``, from @p stored_dir); its
    ``sha256`` stays the standalone pin it is gated against, and an exception row's ``pin_sha256`` is the stored object's.
    """
    row = reference.get(spec.hash())
    if row is None or row["spec"] != spec.key():
        raise GeneratorError(f"the reference has no row for {spec.key()}")
    scan = row.get("rmir_scan") or ""
    exception = exceptions.get(spec.hash())
    if exception is None and spec.hash() not in (listed or {}):
        return Pin(row["sha256"], rmir_scan=scan)
    reason = exception["reason"] if exception else _NONDETERMINISTIC_REASON
    combined = bool(reduce_symbol_of(spec))
    # An exception row names the shipped object: the reference's standalone pin, or for a combined row the stored combined object.
    if exception and exception["spec"] != spec.key():
        raise GeneratorError(
            f"the pinned exception {exception['hash']} names another spec than its reference row"
        )
    if exception and not combined and exception["pin_sha256"] != row["sha256"]:
        raise GeneratorError(
            f"the pinned exception {exception['hash']} is not the pin its reference row names"
        )
    if combined:
        blob = read_stored_combined(spec, op, arch, stored_dir)
        if exception and sha256(blob) != exception["pin_sha256"]:
            raise GeneratorError(
                f"the pinned exception {exception['hash']} is not the stored combined object of the shipped content"
            )
        return Pin(row["sha256"], blob, reason, scan)
    path = reference_dir / f"{spec.hash()}.hsaco"
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise GeneratorError(f"{path}: {exc.strerror}") from exc
    if sha256(blob) != row["sha256"]:
        raise GeneratorError(f"{path} is not the pin its reference row names")
    return Pin(row["sha256"], blob, reason, scan)


def _function_sha256(gate: dict) -> str | None:
    """The function sha256 of the one kernel of a standalone object's @p gate (none for a gate of another shape)."""
    kernels = gate.get("per_kernel", {})
    if len(kernels) != 1:
        return None
    return next(iter(kernels.values())).get("function_sha256")


def _record(
    instance,
    spec: Spec,
    outcome: Outcome,
    op_dir: Path,
    arch: str,
    pin: Pin | None = None,
    listed: nondet.Row | None = None,
    reference_csv: Path = _REFERENCE_CSV,
) -> dict:
    """The manifest record of one row: its build status, and for an ``ok`` row the object and its gates.

    A combined row (one with a reduce symbol) carries @p pin, its sweep pin (``sha256``), and ``ship: combined``: the object is judged by its
    per-kernel gate. When @p pin has bytes the row ships them (the stored combined object of a listed combined row; the sweep's pin of a
    standalone row, ``ship: pin``), with ``pin_reason`` and the sha256 of its rebuild, if any: the object is analysed from those bytes and no
    toolchain is claimed for it. The rebuild of a shipped combined row must have passed its per-kernel gate; the rebuild of a standalone row
    listed in @p listed must be its pin or a recorded variant (``nondet.tolerates``), else ``GeneratorError``.
    """
    record = instance.to_record()
    record.update(
        {
            "build_status": outcome.status,
            "spec": spec.key(),
            "spec_hash": spec.hash(),
            "file": "",
            "sha256": "",
        }
    )
    record["knobs"].update(outcome.geometry or {})
    record["knobs"].pop("schedule", None)
    if spec.kernel in SPLIT_KERNELS:
        record["knobs"]["grid"] = grid_rule_of(spec)
    reduce_symbol = instance.knobs.get("reduce_symbol", "")
    if reduce_symbol != reduce_symbol_of(spec):
        raise GeneratorError(
            f"{instance.name}: the row names reduce symbol {reduce_symbol!r}, its build has {reduce_symbol_of(spec)!r}"
        )
    shipped_pin = pin is not None and pin.blob is not None
    if outcome.status != "ok":
        record["detail"] = outcome.detail
        # A stored combined object ships only with a rebuild that passed the gate.
        if not shipped_pin or reduce_symbol:
            return record
    blob = pin.blob if shipped_pin else outcome.blob
    filename = f"{instance.name}.hsaco"
    where = f"{arch}/{instance.op}/{filename}"
    described = verify(blob, spec, arch, where, reduce_symbol)
    if (
        outcome.geometry
        and outcome.geometry["block_threads"] != described["block_threads"]
    ):
        raise GeneratorError(
            f"{where}: built for {outcome.geometry['block_threads']} threads per workgroup, "
            f"the object says {described['block_threads']}"
        )
    (op_dir / filename).write_bytes(blob)
    delivered = sha256((op_dir / filename).read_bytes())
    if shipped_pin:
        # The pin is not the object the rebuild's gates saw: analyse the shipped bytes (R-MIR: the earlier scan stands).
        gate = _run_gate(
            op_dir / filename, None, spec, reduce_symbol, None, reference_csv
        )
        if reduce_symbol:
            if "pin_gate" not in (outcome.gate or {}):
                raise GeneratorError(f"{where}: the build ran no per-kernel gate")
            gate["pin_gate"] = outcome.gate["pin_gate"]
        elif (
            listed is not None
            and pin.reason == _NONDETERMINISTIC_REASON
            and outcome.blob
        ):
            rebuilt = sha256(outcome.blob)
            if not nondet.tolerates(
                listed,
                rebuilt,
                _function_sha256(outcome.gate or {}),
                _function_sha256(gate),
            ):
                raise GeneratorError(
                    f"{instance.name}: the rebuild {rebuilt[:8]} is neither its pin {pin.sha256[:8]} nor a recorded variant of it "
                    "(tests/data/sdpa_bwd_nondeterministic.csv): sample and list it"
                )
    else:
        gate = outcome.gate
    _, names = _signature(_PARAMS[_params_key(spec)])
    gates_field: dict | str
    if gate is not None:
        rmir = gate["rmir"]
        resources_field = gate["resources"]
        gates_field = {
            "object_sha256": gate["object_sha256"],
            "object_matches_delivered": gate["object_sha256"] == delivered,
            "rmir": {
                k: rmir[k]
                for k in ("verdict", "spill_findings", "other_findings", "kernels")
            },
            "static_1087": gate["static_1087"],
        }
    else:
        resources_field = {
            "vgpr": described["vgpr_count"],
            "agpr": described.get("agpr_count", 0),
            "vgpr_total": described["vgpr_count"],
            "sgpr": described.get("sgpr_count", 0),
            "sgpr_spill": described.get("sgpr_spill_count", 0),
            "vgpr_spill": described.get("vgpr_spill_count", 0),
            "scratch_bytes": described.get("private_segment_fixed_size", 0),
            "lds_bytes": described["group_segment_fixed_size"],
        }
        gates_field = "n/a"
    record.update(
        {
            "block": [described["block_threads"], 1, 1],
            "grid_rule": grid_rule_of(spec),
            "args": arg_records(names, described["signature"]),
            "file": filename,
            "symbol": described["symbol"],
            "bytes": len(blob),
            "sha256": delivered,
            "kernarg_segment_size": described["kernarg_segment_size"],
            "lds_bytes": described["group_segment_fixed_size"],
            "vgprs": described["vgpr_count"],
            "vgpr_spills": described.get("vgpr_spill_count", 0),
            "named_args": described["named_args"],
            "resources": resources_field,
            "gates": gates_field,
        }
    )
    if reduce_symbol:
        if "pin_gate" not in gate:
            raise GeneratorError(f"{where}: the build ran no per-kernel gate")
        reduce = described["reduce"]
        _, reduce_names = _signature(_PARAMS["dbias_reduce"])
        record.update(
            {
                "reduce_block": [reduce["block_threads"], 1, 1],
                "reduce_args": arg_records(reduce_names, reduce["signature"]),
                "reduce_resources": gate["per_kernel"][reduce_symbol]["resources"],
                "pin_sha256": pin.sha256,
                "ship": "combined",
            }
        )
        if shipped_pin:
            record.update(
                {
                    "pin_reason": pin.reason,
                    "rebuilt_sha256": sha256(outcome.blob),
                }
            )
        record["gates"]["pin_gate"] = gate["pin_gate"]
    elif shipped_pin:
        record.update(
            {
                "pin_sha256": pin.sha256,
                "ship": "pin",
                "pin_reason": pin.reason,
                "rebuilt_sha256": sha256(outcome.blob) if outcome.blob else "",
                "rebuilt_rmir": (outcome.gate or {}).get("rmir", {}).get("verdict", ""),
            }
        )
    return record


def _stop_reasons(records: list[dict], pins: list[Pin | None]) -> list[str]:
    """Why a run ships nothing (@p pins parallel to @p records).

    A freshly built row (no ``pin_reason``) stops the run unless it built ``ok``, was scanned and its R-MIR verdict is not red (a
    row that was not scanned stops it), and is its pin (an unlisted nondeterministic row is not); a combined row also needs a green
    per-kernel gate. A row that ships its pin builds nothing the run ships: it stops the run only when its rebuild is the pin and that
    rebuild scans red, for a nondeterministic pin (the pin is a #1087 object). A row that ships a stored pin (``pin_reason``) also stops
    the run unless its reference row records the pin's own scan: ``rmir_scan`` ``clean`` (the sweep's R-MIR scan of the pinned object) or
    ``exception`` (a pinned exception, covered by a device screen instead).
    """
    reasons = []
    for record, pin in zip(records, pins):
        status = record["build_status"]
        if record.get("pin_reason") and (
            pin is None or pin.rmir_scan not in _RMIR_SCANS
        ):
            reasons.append(
                f"{record['name']}: the pin {record['sha256'][:8]} has no recorded clean R-MIR scan "
                f"(rmir_scan {pin.rmir_scan if pin else None!r} in tests/data/sdpa_bwd_reference.csv)"
            )
        if record.get("ship") == "pin":
            if (
                record["pin_reason"] == _NONDETERMINISTIC_REASON
                and record["rebuilt_sha256"] == record["sha256"]
                and record["rebuilt_rmir"] == "red"
            ):
                reasons.append(
                    f"{record['name']}: the pin {record['sha256'][:8]} is its own rebuild and has an R-MIR spill finding"
                )
            continue
        if status != "ok":
            reasons.append(f"{record['name']}: {status}: {record.get('detail', '')}")
            continue
        gates = record.get("gates")
        verdict = gates["rmir"]["verdict"] if isinstance(gates, dict) else "ok"
        if record.get("pin_reason"):
            pass
        elif verdict == "red":
            reasons.append(
                f"{record['name']}: R-MIR spill finding (rmRedundantSpills, {gates['rmir']['spill_findings']})"
            )
        elif verdict not in ("ok", "known"):
            reasons.append(f"{record['name']}: R-MIR {verdict}")
        elif (
            record.get("ship") is None
            and pin is not None
            and record["sha256"] != pin.sha256
        ):
            reasons.append(
                f"{record['name']}: the build {record['sha256'][:8]} is not its pin {pin.sha256[:8]} and the row is not in "
                "tests/data/sdpa_bwd_nondeterministic.csv: sample and list it"
            )
        if (
            record.get("ship") == "combined"
            and record.get("pin_reason") not in _PIN_REASONS
            and record["gates"]["pin_gate"]["verdict"] != "ok"
        ):
            problems = "; ".join(record["gates"]["pin_gate"]["problems"])
            reasons.append(f"{record['name']}: per-kernel gate red: {problems}")
    return reasons


# The tail-zero companions (``generators/gen_sdpa_bwd_tailzero.py``) are kept once per arch family, in the dQ arch folder.
_TAILZERO_HOME_OP = "sdpa_bwd_dq"
_TAILZERO_ROLE = "tailzero"
# The V-head object (``tailzero_hv``) is the tail-zero launch of a ``u2=dq`` row.
_TAILZERO_ROLES = (_TAILZERO_ROLE, "tailzero_hv")

# Builds the unpinned companions of an op into its folder and returns their manifest entries: ``(arch, op_dir) -> entries``.
CompanionBuilder = Callable[[str, Path], list[dict]]


def write_companions(op_dir: Path, companions: list[dict]) -> None:
    """List the companion objects in the manifest of @p op_dir (``companions``, after ``instances``) and in its SOURCE.md."""
    path = op_dir / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["companions"] = companions
    path.write_text(_dumps(manifest) + "\n", encoding="utf-8")
    source_md = source_md_path(op_dir)
    lines = [
        "",
        "## Companion objects",
        "",
        "Objects the instances launch beside their own, named by Spec hash.",
        "",
        "| Object | Symbol | SHA256 |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| `{c['file']}` (`{c['spec']}`) | `{c['symbol']}` | `{c['sha256'][:16]}` |"
        for c in companions
    ]
    text = source_md.read_text(encoding="utf-8").rstrip("\n")
    source_md.write_text(text + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def dq_tailzero_companions(arch: str, op_dir: Path) -> list[dict]:
    """The tail-zero ``companions`` entries (roles ``tailzero`` and ``tailzero_hv``) of the op in @p op_dir (a sibling of ``sdpa_bwd_dq``), read from the dQ manifest of @p arch.

    Each entry is the dQ manifest's, with ``file`` pointing at the dQ arch folder: ``../../sdpa_bwd_dq/<arch>/<name>``. Nothing is
    built or copied. ``GeneratorError`` when the dQ manifest, an entry or its object is missing, or the object is not the entry's sha256.
    """
    home = op_dir.parent.parent / _TAILZERO_HOME_OP / arch
    manifest_path = home / MANIFEST_NAME
    first = f"generate {_TAILZERO_HOME_OP} {arch} first, into the same content root"
    if not manifest_path.is_file():
        raise GeneratorError(f"{manifest_path} is missing: {first}")
    entries = [
        c
        for c in json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "companions", []
        )
        if c["spec"].split(",")[0] in _TAILZERO_ROLES
    ]
    if not entries:
        raise GeneratorError(
            f"{manifest_path} lists no {_TAILZERO_ROLE} companion: {first}"
        )
    for entry in entries:
        path = home / entry["file"]
        if not path.is_file():
            raise GeneratorError(f"{path} is missing: {first}")
        if sha256(path.read_bytes()) != entry["sha256"]:
            raise GeneratorError(
                f"{path} is not the {entry['spec']} object {manifest_path} records: {first}"
            )
    return [
        {**entry, "file": f"../../{_TAILZERO_HOME_OP}/{arch}/{entry['file']}"}
        for entry in entries
    ]


def rows_of(
    op: str, arch: str, only: set[str] | None = None
) -> tuple[list, list[Spec]]:
    """(instances, specs) of the CDNA-family rows of @p op on @p arch (all of gfx950's, the fp32 rows of gfx942 and gfx90a), in table order."""
    kind = op.removeprefix("sdpa_bwd_")
    instances = [
        i for i in instances_for(op, arch) if family(arch, i.dtype, kind) == "cdna"
    ]
    if only is not None:
        unknown = only - {to_spec(i, arch).hash() for i in instances}
        if unknown:
            raise GeneratorError(f"{op} has no row with hash {sorted(unknown)}")
        instances = [i for i in instances if to_spec(i, arch).hash() in only]
    return instances, [to_spec(instance, arch) for instance in instances]


def build_rows(
    op: str,
    arch: str,
    instances: list,
    specs: list[Spec],
    op_dir: Path,
    reference_dir: Path | None,
    reference_csv: Path,
    exceptions_csv: Path = _EXCEPTIONS_CSV,
    rebuild_unstable: bool | None = None,
    nondeterministic_csv: Path = nondet.NONDETERMINISTIC_CSV,
    stored_dir: Path | None = None,
) -> tuple[list[dict], list[str], list[Outcome]]:
    """Build the CDNA-family rows @p specs (spelled by @p instances) of @p op on @p arch into @p op_dir (created when missing).

    @p rebuild_unstable (default: for a shipped op) lets a row whose build is unstable be rebuilt in a fresh process (``compile_specs``);
    ``_sdpa_bwd_split_build`` passes True for the CDNA-family rows of gfx942 and gfx90a, as the shipped ops do.

    Returns (manifest records in row order, the reasons a row stops the run, the outcomes). The pins of the exception rows and of the rows
    of the nondeterministic list @p nondeterministic_csv, the combined rows' gate references and the stored combined objects (@p stored_dir,
    ``generate``) come from @p reference_dir and @p reference_csv.
    """
    shipped = op in _SHIPPED_OPS
    pins: list[Pin | None] = [None] * len(specs)
    if reference_dir is not None:
        reference = read_reference(reference_csv)
        exceptions = read_exceptions(exceptions_csv)
        listed = read_nondeterministic(arch, reference, specs, nondeterministic_csv)
        pins = [
            load_pin(
                spec, reference_dir, reference, exceptions, listed, stored_dir, op, arch
            )
            for spec in specs
        ]
    outcomes = compile_specs(
        specs,
        arch,
        reference_dir,
        reference_csv,
        rebuild_unstable=shipped if rebuild_unstable is None else rebuild_unstable,
        shipped_pins=frozenset(
            spec.hash()
            for spec, pin in zip(specs, pins)
            if pin
            and pin.blob
            and (not reduce_symbol_of(spec) or pin.reason in _PIN_REASONS)
        ),
    )
    op_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for instance, spec, outcome, pin in zip(instances, specs, outcomes, pins):
        try:
            records.append(
                _record(
                    instance,
                    spec,
                    outcome,
                    op_dir,
                    arch,
                    pin,
                    listed.get(spec.hash()) if reference_dir is not None else None,
                    reference_csv,
                )
            )
        except GeneratorError as exc:
            failed = Outcome(
                "error",
                detail=" ".join(str(exc).split())[:500],
                geometry=outcome.geometry,
            )
            records.append(_record(instance, spec, failed, op_dir, arch))
    return records, (_stop_reasons(records, pins) if shipped else []), outcomes


def generate(
    op: str,
    arch: str,
    out_root: Path,
    only: set[str] | None = None,
    reference_dir: Path | None = None,
    reference_csv: Path | None = None,
    exceptions_csv: Path = _EXCEPTIONS_CSV,
    nondeterministic_csv: Path = nondet.NONDETERMINISTIC_CSV,
    build_tailzero: CompanionBuilder | None = None,
    stored_dir: Path | None = None,
) -> int:
    """Build every row of @p op (or the rows whose Spec hash is in @p only) for @p arch (gfx950; the other arches of the backward ops
    have rows of both families and are built by ``_sdpa_bwd_split_build`` or ``_sdpa_bwd_rdna_build``).

    @p build_tailzero, when given, supplies the op's tail-zero companions (``(arch, op_dir) -> manifest entries``, objects written into
    ``op_dir`` if it builds them); they have no pin and no reference row, so they are no row of this run. A failure ships nothing.

    Writes ``<out_root>/<op>/<arch>/``; returns the number of ``error`` rows. The
    directory must not hold files already. The manifest records the toolchain, ROCm version
    included (``ROCM_PATH`` or ``ROCM_VERSION`` must name it).

    An op in ``_SHIPPED_OPS`` ships the objects it builds (a row with two objects is rebuilt, ``compile_specs``), except the rows of
    ``tests/data/sdpa_bwd_pinned_exceptions.csv`` (@p exceptions_csv) and of the nondeterministic list (@p nondeterministic_csv): a
    standalone row ships the sweep's pin and a combined row the combined object stored in the shipped content under @p stored_dir
    (``<stored_dir>/<op>/<arch>/manifest.json``; required when a listed combined row is built, and never the directory being written). A
    listed row's rebuild must still be its pin or a recorded variant (module docstring, "Nondeterministic builds"); the run raises ``GeneratorError``,
    with nothing left in the op directory, when a row has to stop the run (``_stop_reasons``). It needs @p reference_dir (the sweep's
    pins, ``<hash>.hsaco``, checked against the rows of @p reference_csv, the arch's reference CSV): the
    pins of the standalone pinned rows are shipped from it and the combined rows are gated against it. No other op takes one.
    """
    refusal = _refuse({op}, arch)
    if refusal:
        raise GeneratorError(refusal)
    if arch != "gfx950" and op != "sdpa_bwd_dsink_reduce":
        raise GeneratorError(
            f"{op} on {arch} has rows of both families: build it with _sdpa_bwd_split_build, which writes one manifest"
        )
    shipped = op in _SHIPPED_OPS
    if shipped != (reference_dir is not None):
        raise GeneratorError(
            f"{op} ships the sweep's pins for its exception rows and needs --reference-dir"
            if shipped
            else f"{op} takes no reference directory"
        )
    if env.rocm_version() == "unknown":
        raise GeneratorError(
            "the ROCm version is unknown: set ROCM_PATH to the ROCm install the build compiles against"
        )
    instances, specs = rows_of(op, arch, only)
    op_dir = out_root / op / arch
    if not _empty_dir(op_dir):
        raise GeneratorError(f"{op_dir} is not empty")
    env.assert_flydsl_version()
    env.prepare(arch)
    records, reasons, outcomes = build_rows(
        op,
        arch,
        instances,
        specs,
        op_dir,
        reference_dir,
        reference_csv or _REFERENCE_CSV,
        exceptions_csv,
        nondeterministic_csv=nondeterministic_csv,
        stored_dir=stored_dir,
    )
    if reasons:
        for written in op_dir.iterdir():
            written.unlink()
        raise GeneratorError(
            f"{len(reasons)} row(s) stop the run, nothing is shipped:\n  "
            + "\n  ".join(reasons)
        )
    companions = []
    if build_tailzero is not None:
        try:
            companions = build_tailzero(arch, op_dir)
        except GeneratorError:
            for written in op_dir.iterdir():
                written.unlink()
            raise
    # None of these kernels comes from AITER, so its pin is no part of how the bytes came to be.
    provenance = env.provenance(arch)
    provenance.pop("aiter_kernels_commit", None)
    write_op_manifest(op_dir, arch, op, provenance, records)
    source_md = _complete_source_md(refresh_source_md(op_dir), op, arch, records)
    if companions:
        write_companions(op_dir, companions)

    status = {
        s: sum(r["build_status"] == s for r in records)
        for s in ("ok", "dual_object", "error")
    }
    red = sum(
        1
        for r in records
        if isinstance(r.get("gates"), dict)
        and r["gates"].get("rmir", {}).get("verdict") == "red"
    )
    print(f"{op}: {status}, {red} with an R-MIR spill finding; wrote {op_dir}")
    for spec, outcome in zip(specs, outcomes):
        if outcome.attempts > 1:
            print(f"{spec.hash()}: built in {outcome.attempts} attempts")
    print(f"refreshed {source_md}")
    return status["error"]


def run_op(
    op: str,
    description: str,
    argv: list[str] | None = None,
    other_arches: dict[str, Callable] | None = None,
    build_tailzero: CompanionBuilder | None = None,
) -> int:
    """The command line of one backward op's generator (``gen_<op>.py``).

    @p other_arches maps an arch this module does not build alone to ``generate(op, arch, out_root, only, reference_dir, stored_dir)`` of
    the module that builds it.
    @p build_tailzero is the op's tail-zero companion supplier for the arches this module builds (``generate``).
    """
    other_arches = other_arches or {}
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--arch", required=True, help="GPU target; one arch per invocation"
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="content root to write <op>/<arch>/ under; <op>/<arch>/ must be empty",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated Spec hashes: build just those rows (debugging)",
    )
    if op in _SHIPPED_OPS:
        parser.add_argument(
            "--reference-dir",
            type=Path,
            default=None,
            help="the sweep's pinned objects, <hash>.hsaco (required): the standalone pinned rows ship them, the combined rows are gated against them",
        )
        parser.add_argument(
            "--stored-dir",
            type=Path,
            default=None,
            help="the shipped content root as it was before this regeneration (<op>/<arch>/manifest.json and objects), kept aside: "
            "a listed combined row ships its object from it (required for the dq and merged ops of gfx950 and the dq op of gfx942 and gfx90a)",
        )
    args = parser.parse_args(argv)
    refusal = None if args.arch in other_arches else _refuse({op}, args.arch)
    if refusal:
        print(f"error: {refusal}", file=sys.stderr)
        return 1
    only = set(args.only.split(",")) if args.only else None
    reference_dir = getattr(args, "reference_dir", None)
    stored_dir = getattr(args, "stored_dir", None)
    try:
        if args.arch in other_arches:
            errors = other_arches[args.arch](
                op,
                args.arch,
                args.out_dir,
                only,
                reference_dir,
                stored_dir=stored_dir,
            )
        else:
            errors = generate(
                op,
                args.arch,
                args.out_dir,
                only,
                reference_dir,
                build_tailzero=build_tailzero,
                stored_dir=stored_dir,
            )
    except (GeneratorError, env.FlydslEnvError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(run())
