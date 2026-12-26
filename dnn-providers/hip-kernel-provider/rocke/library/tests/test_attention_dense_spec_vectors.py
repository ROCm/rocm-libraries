# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Drift guard for the C++ mirror of the shared dense attention spec.

``kernels/common/attention_dense_spec.py`` has a C++ port
(``platform/cpp/instances/common/attention_dense_spec.cpp``). Its verdicts,
reject reasons, block orders and kernel names do not all reach the emitted IR,
so the byte-identity gate cannot keep the two in step. Instead, both engines are
pinned to one file, ``platform/tests/golden/attention_dense_spec_vectors.json``
(platform owns it: it is the C ABI's contract):

* this test recomputes every case with the current Python and requires the
  recorded answers;
* the C++ test ``rocke_attention_dense_spec``
  (``platform/tests/instances/test_attention_dense_spec.cpp``) embeds the same
  file at build time and requires the same answers from the C++ port.

So a change to the Python spec fails here first. After an intended change:
regenerate the file (``python test_attention_dense_spec_vectors.py
--regenerate``) and run the C++ test. If a rule the C++ port mirrors changed,
mirror it there too; a subclass's name parts and hook answers are recorded C
inputs, so a change to those alone needs no C++ edit.

Each case is built without running ``__post_init__`` so invalid specs can be
recorded too; the validator is then called explicitly, as
``check_dense_spec_preflight`` does. Pure host code -- no GPU, no compiler.

Three kinds of table:

* ``cases`` run the base class: one case per reject reason, the extent edges,
  hand-picked boundaries, then ``_GENERATED_COUNT`` specs drawn with a fixed
  seed around the auto block-order thresholds. A hand-picked table keeps
  missing the next boundary; the seeded slice is what covers the rest.
* ``hook_tables`` hold one table per shipped subclass the C++ port serves
  (``Gfx950AttentionDenseSpec``, ``Gfx942AttentionDenseSpec``). Each records the
  class's per-class answers (``supports_*`` flags, both decode sets) and, per
  case, its name parts and ``lookahead``: whether the spec sees keys ahead of its
  diagonal (gfx950 ``right_bound != 0``), which turns ``_aligned_causal`` off.
  The C++ test feeds them through the traits and name-parts structs, the
  ``lookahead`` argument, and a validator context distinct from the spec.
  Each hook case must be judged the same by the base checks with those hooks and
  by the class's full ``__post_init__`` (the generator refuses it otherwise), so
  the C++ port, which has only the base checks, owes the same answer.
  ``kernel_name`` is the shared ``AttentionDenseSpec.kernel_name`` (gfx942
  appends its own suffix in its own port).
* ``test_hook_tables_exercise_every_hook`` reverts each hook a class overrides,
  one at a time, and requires a recorded answer to change: a port that ignores
  that hook then fails the C++ test.

Paged geometries with fewer than one wave (``block_m < 32``) or more waves than
``block_n`` rows are refused by ``paged_tile_check`` with a ``ValueError``, like
every other reject, so every reason is recorded and compared verbatim.
"""

from __future__ import annotations

import inspect
import json
import random
import sys
from dataclasses import MISSING, fields
from pathlib import Path

from kernels.common.attention_dense_decode import NONPERSIST_DECODES, PERSIST_DECODES
from kernels.common.attention_dense_spec import (
    DENSE_TILE_GEOMETRIES,
    AttentionDenseSpec,
    check_dense_spec_preflight,
)
from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec
from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec
from rocke.core.golden_file import rerecord_command, stamp_fingerprint

# Source tree: rocke/platform/tests/golden. Installed tree (library tests under
# tests/library/tests, platform tests under tests/): tests/golden.
_ROOT = Path(__file__).resolve().parents[2]
VECTORS = next(
    (
        p
        for p in (
            _ROOT
            / "platform"
            / "tests"
            / "golden"
            / "attention_dense_spec_vectors.json",
            _ROOT / "golden" / "attention_dense_spec_vectors.json",
        )
        if p.is_file()
    ),
    _ROOT / "platform" / "tests" / "golden" / "attention_dense_spec_vectors.json",
)
CPP_MIRROR = "platform/cpp/instances/common/attention_dense_spec.cpp"
# This golden's name in the golden index, printed in its re-record command.
GOLDEN_NAME = "attention_dense_spec_vectors"

_BASE = dict(
    batch=1,
    seqlen_q=512,
    seqlen_kv=512,
    num_query_heads=8,
    num_kv_heads=2,
    head_size=128,
)

# One case per reject reason (each reached by the smallest change from _BASE), the
# 32-bit and paged extent edges, the boundary on each side of every comparison,
# and valid specs that exercise every persistent and non-persistent decode/name token.
_CASES: tuple[dict, ...] = (
    # ---- __post_init__ rejects, in validator order ----
    dict(dtype="fp32"),
    dict(dtype=None),
    dict(block_m=0),
    dict(block_m=-32),
    dict(block_n=0),
    dict(block_n=48),
    dict(head_size=96),
    dict(head_size=0),
    dict(lds_k_group_pad=4),
    dict(lds_k_group_pad=-8),
    dict(causal=False, causal_bottom_right=True),
    dict(seqlen_q=1024, causal_bottom_right=True),
    dict(ragged=True, seqlen_q=0),
    dict(ragged=True, seqlen_q=300, causal=False),
    dict(ragged=True, seqlen_q=500, varlen=True),
    dict(ragged=True, seqlen_q=500, sliding_window=64),
    # partial_tile_reason's other branches: only seqlen_kv partial, both, neither.
    dict(ragged=True, seqlen_kv=500, sliding_window=64),
    dict(ragged=True, seqlen_q=500, seqlen_kv=500, sliding_window=64),
    dict(ragged=True, sliding_window=64),
    dict(seqlen_q=500),
    dict(seqlen_kv=500),
    dict(seqlen_q=-256),
    dict(num_kv_heads=3),
    dict(num_kv_heads=0),
    dict(num_kv_heads=-2),
    dict(persistent=True, num_persistent=0),
    dict(persistent=True, num_persistent=-1),
    dict(persist_decode=None),
    dict(persist_decode="it's"),
    dict(persist_decode='x"y'),
    dict(nonpersist_decode=None),
    dict(nonpersist_decode="bogus"),
    dict(chiplet_num_xcds=0),
    dict(chiplet_num_xcds=-1),
    dict(nonpersist_decode="hq_minor_swz", num_query_heads=7, num_kv_heads=1),
    dict(persistent=True, persist_decode="hq_minor_swz", num_persistent=257),
    dict(persistent=True, persist_decode="xcd_local", num_persistent=257),
    dict(
        persistent=True,
        persist_decode="xcd_local",
        num_persistent=256,
        num_query_heads=12,
        num_kv_heads=2,
    ),
    dict(
        persistent=True, persist_decode="hq_minor_swz", num_persistent=256, seqlen_q=768
    ),
    dict(persistent=True, persist_decode="gqa_pair", num_persistent=4, causal=False),
    dict(
        persistent=True,
        persist_decode="gqa_pair",
        num_persistent=4,
        ragged=True,
    ),
    dict(persistent=True, persist_decode="gqa_pair", num_persistent=4, seqlen_q=768),
    dict(
        persistent=True,
        persist_decode="gqa_pair",
        num_persistent=4,
        num_query_heads=6,
    ),
    dict(persistent=True, persist_decode="gqa_pair", num_persistent=8),
    dict(
        persistent=True,
        persist_decode="gqa_pair_2phase",
        num_persistent=1,
        num_query_heads=1,
        num_kv_heads=1,
    ),
    dict(persistent=True, persist_decode="gqa_pair_2phase", num_persistent=4),
    # gqa_pair_2phase's own preconditions (_aligned_causal_error, even NQB).
    dict(
        persistent=True,
        persist_decode="gqa_pair_2phase",
        num_persistent=8,
        causal=False,
    ),
    dict(
        persistent=True,
        persist_decode="gqa_pair_2phase",
        num_persistent=8,
        ragged=True,
    ),
    dict(
        persistent=True,
        persist_decode="gqa_pair_2phase",
        num_persistent=8,
        seqlen_q=768,
    ),
    # Each term of _aligned_causal_error's layout check on its own.
    dict(persistent=True, persist_decode="gqa_pair", num_persistent=4, varlen=True),
    dict(persistent=True, persist_decode="gqa_pair", num_persistent=4, paged=True),
    dict(sliding_window=-64),
    dict(causal=False, sliding_window=64),
    dict(sliding_window=100),
    # The window cap (I32_FAR): it comes before the block_n multiple check.
    dict(sliding_window=1 << 30),
    dict(sliding_window=2147483647),
    dict(sliding_window=(1 << 30) - 64),
    dict(varlen=True, persistent=True),
    dict(varlen=True, causal=False),
    dict(waves_per_eu=0),
    dict(waves_per_eu=9),
    dict(paged=True, block_size=0),
    dict(paged=True, block_size=48),
    dict(paged=True, block_size=128),
    dict(paged=True, block_size=4),
    dict(paged=True, block_size=8, num_kv_blocks=64, sliding_window=256),
    dict(
        paged=True,
        block_size=8,
        block_m=1024,
        block_n=224,
        seqlen_q=1024,
        seqlen_kv=448,
        num_kv_blocks=64,
        sliding_window=224,
    ),
    # Division by zero: block_m < 32, and more waves than block_n rows.
    dict(paged=True, block_m=16, block_size=16),
    dict(paged=True, block_m=2048, seqlen_q=2048, block_n=32, block_size=16),
    dict(paged=True, block_size=16, num_kv_blocks=0),
    dict(paged=True, block_size=16, num_kv_blocks=1 << 20),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=65536,
        num_kv_heads=8,
        sliding_window=256,
    ),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=65536,
        num_kv_heads=-8,
        sliding_window=256,
    ),
    dict(paged=True, block_size=16, num_kv_blocks=1 << 20, use_i64_kv_addr=True),
    dict(use_i64_kv_addr=True),
    # A single page past the i32 buffer range: i64 cache addressing does not help,
    # the page itself is the i32-addressed unit.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=1,
        num_query_heads=1 << 19,
        num_kv_heads=1 << 19,
    ),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=1,
        num_query_heads=1 << 19,
        num_kv_heads=1 << 19,
        use_i64_kv_addr=True,
    ),
    # The i32 K/V bound itself (8 KiB pages): a cache of exactly
    # I32_KV_BUFFER_BYTES stays on i32 pages, one page more needs i64.
    dict(paged=True, block_size=16, num_kv_blocks=262136),
    dict(paged=True, block_size=16, num_kv_blocks=262137),
    # Paged K/V is bounded by its cache, not the logical extent: a short chunk over
    # 2 GiB of keys is valid on i64 pages, refused contiguous.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=1 << 18,
        use_i64_kv_addr=True,
        varlen=True,
        causal_bottom_right=True,
        seqlen_kv=1 << 22,
    ),
    # A paged batch whose packed K batch stride is past i32: the body ignores the
    # stride kernargs, so the launch passes 0 instead of refusing the spec.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=65536,
        use_i64_kv_addr=True,
        varlen=True,
        batch=2,
        num_query_heads=32,
        num_kv_heads=32,
        seqlen_q=128,
        seqlen_kv=1 << 19,
    ),
    dict(causal_bottom_right=True, seqlen_kv=1 << 22),
    dict(paged=True, block_size=16, num_kv_blocks=64, batch=2),
    dict(paged=True, block_size=16, num_kv_blocks=64, varlen=True),
    dict(paged=True, block_size=16, num_kv_blocks=64, varlen=True, seqlen_kv=1024),
    # Top-left paged varlen with longer queries than keys, windowed: rows past
    # kv_len + window have no key.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        batch=2,
        seqlen_q=1024,
        sliding_window=256,
    ),
    # Paged varlen: lengths are maxima (no whole-tile rule), and several sequences
    # take the head-band order, or qb_minor when the heads do not fill the XCDs.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        batch=3,
        seqlen_q=1000,
        seqlen_kv=1000,
    ),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        batch=3,
        num_query_heads=12,
        num_kv_heads=2,
    ),
    dict(paged=True, block_size=16, num_kv_blocks=64, persistent=True),
    dict(paged=True, block_size=16, num_kv_blocks=64, head_size=64),
    dict(paged=True, block_size=16, num_kv_blocks=64),
    # Paged tile fit: too few rows per page, then a page that is no multiple of them.
    dict(paged=True, block_size=16, num_kv_blocks=64, block_m=32),
    dict(paged=True, block_size=32, num_kv_blocks=64, block_n=96, seqlen_kv=576),
    # Paged needs whole KV tiles (a ragged spec gets past the base tile rule).
    dict(paged=True, block_size=16, num_kv_blocks=64, ragged=True, seqlen_kv=544),
    dict(paged=True, block_size=16, num_kv_blocks=64, causal=False),
    dict(paged=True, block_size=16, num_kv_blocks=64, causal_bottom_right=True),
    # Paged varlen shifts each sequence's diagonal: unequal maxima pass, q > kv not.
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        seqlen_kv=1024,
        causal_bottom_right=True,
    ),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        seqlen_q=1024,
        causal_bottom_right=True,
    ),
    # Swizzled Head-first auto order: contiguous takes it, paged keeps bt_hkv_minor.
    dict(
        seqlen_q=8192,
        seqlen_kv=8192,
        num_query_heads=256,
        num_kv_heads=256,
        causal=True,
    ),
    dict(
        seqlen_q=8192,
        seqlen_kv=8192,
        num_query_heads=256,
        num_kv_heads=256,
        causal=True,
        paged=True,
        block_size=16,
        num_kv_blocks=512,
    ),
    dict(
        use_sinks=True, paged=True, block_size=16, num_kv_blocks=64, sliding_window=256
    ),
    dict(
        use_sinks=True,
        paged=True,
        varlen=True,
        causal_bottom_right=True,
        block_size=16,
        num_kv_blocks=64,
        seqlen_q=256,
        seqlen_kv=1024,
    ),
    dict(use_sinks=True, varlen=True),
    dict(use_sinks=True, varlen=True, causal_bottom_right=True, seqlen_kv=1024),
    dict(use_sinks=True, varlen=True, sliding_window=128),
    # ---- one step either side of a validator comparison ----
    dict(num_kv_heads=7),
    dict(seqlen_q=320),
    dict(ragged=True, seqlen_kv=0),
    dict(causal_bottom_right=True),
    dict(waves_per_eu=8),
    dict(num_persistent=0),
    dict(persist_decode="qb_majorx"),
    dict(persist_decode="qb_maj"),  # string compares are exact, not prefix
    dict(dtype="bf16x"),
    dict(persist_decode="a\\b"),
    dict(persist_decode="a\nb"),
    dict(persist_decode="a\x01b"),
    # ---- preflight rejects (the spec itself is valid) ----
    dict(batch=0),
    dict(batch=-1),
    dict(seqlen_kv=-512),
    dict(num_query_heads=0, num_kv_heads=-2),
    dict(block_m=128, block_n=96, seqlen_q=384, seqlen_kv=384),
    dict(seqlen_q=65536, seqlen_kv=65536, num_query_heads=128, num_kv_heads=128),
    dict(
        batch=2147483647,
        seqlen_q=2147483520,
        seqlen_kv=2147483520,
        num_query_heads=2147483647,
        num_kv_heads=2147483647,
        block_m=128,
    ),
    dict(batch=2048, seqlen_q=65536, seqlen_kv=64, num_query_heads=8, num_kv_heads=8),
    dict(seqlen_q=131072, seqlen_kv=64, num_query_heads=128, num_kv_heads=1),
    dict(batch=1953125),
    # The byte-addressed Q of the ragged and paged varlen bodies: 2 * Q/O elements
    # at the limit while the element count and K/V stay under theirs.
    dict(
        ragged=True,
        seqlen_q=65500,
        seqlen_kv=65500,
        num_query_heads=256,
        num_kv_heads=2,
    ),
    dict(
        paged=True,
        block_size=16,
        num_kv_blocks=64,
        varlen=True,
        seqlen_q=65500,
        seqlen_kv=65500,
        num_query_heads=256,
        num_kv_heads=2,
    ),
    dict(seqlen_q=65536, seqlen_kv=65536, num_query_heads=256, num_kv_heads=2),
    dict(batch=2147483647, seqlen_kv=1048576, num_kv_heads=8),
    # A ragged Q is bounded in BYTES, so it rejects at half the element count the
    # element-addressed paths take. Q/O is 1310720000 elements (under the limit) and
    # 2621440000 B (over), and K/V is an order of magnitude under, so only the ragged
    # Q/O byte bound can fire.
    dict(
        ragged=True,
        batch=8,
        seqlen_q=40000,
        seqlen_kv=40000,
        num_query_heads=32,
        num_kv_heads=8,
    ),
    # ---- valid specs: every kernel-name token ----
    {},
    dict(seqlen_q=65536, seqlen_kv=65536, num_query_heads=127, num_kv_heads=127),
    # The accepting side of the ragged byte bound: Q/O is 2113929216 B, just under.
    # Pairs with the reject above so tightening the bound further cannot go unnoticed.
    dict(
        ragged=True,
        batch=64,
        seqlen_q=16128,
        seqlen_kv=16128,
        num_query_heads=8,
        num_kv_heads=8,
    ),
    dict(causal=False, dtype="fp16", lazy_rescale=False),
    dict(head_size=64, lds_k_group_pad=0, block_m=128),
    dict(head_size=64, block_n=32, lds_k_group_pad=16),
    dict(seqlen_q=256, seqlen_kv=1024, causal_bottom_right=True, sliding_window=256),
    dict(ragged=True, seqlen_q=500, seqlen_kv=500, use_sinks=True),
    dict(varlen=True, batch=4, sliding_window=128),
    dict(paged=True, block_size=16, num_kv_blocks=64, sliding_window=256),
    dict(persistent=True, num_persistent=304, interleave=True),
    dict(persistent=True, num_persistent=4, batch=16, seqlen_q=2048, seqlen_kv=2048),
    dict(persistent=True, num_persistent=4, persist_decode="qb_major", batch=16),
    dict(persistent=True, num_persistent=256, persist_decode="hkv_major"),
    dict(persistent=True, num_persistent=8, num_kv_heads=8, batch=64),
    dict(persist_decode="gqa_pair"),  # known but inactive on the non-persistent grid
    dict(nonpersist_decode="qb_minor"),
    dict(nonpersist_decode="bt_hkv_minor"),
    dict(
        nonpersist_decode="hq_minor_swz",
        num_query_heads=8,
        num_kv_heads=8,
        chiplet_num_xcds=4,
    ),
    dict(chiplet_num_xcds=4),
    dict(
        persistent=True,
        num_persistent=256,
        persist_decode="bt_hkv_minor",
        chiplet_num_xcds=4,
    ),
    dict(
        persistent=True,
        num_persistent=256,
        persist_decode="hq_minor_swz",
        num_query_heads=8,
        num_kv_heads=8,
        seqlen_q=768,
        sliding_window=64,
    ),
    dict(persistent=True, num_persistent=4, persist_decode="gqa_pair"),
    dict(persistent=True, num_persistent=8, persist_decode="gqa_pair_2phase"),
    dict(persistent=True, num_persistent=256, persist_decode="xcd_local"),
    dict(batch=64, seqlen_q=4096, num_query_heads=8, num_kv_heads=8),
    # The auto persist decode one CTA either side of its threshold.
    dict(persistent=True, num_persistent=32, batch=8),
    dict(persistent=True, num_persistent=33, batch=8),
    dict(ragged=True, seqlen_q=500, seqlen_kv=500, persistent=True, num_persistent=4),
    # Auto-decode boundaries a one-token C change crossed unseen (review, 10-29).
    # work == 8*NP exactly: hq_minor_swz needs work > 8*NP.
    dict(
        batch=8,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=8,
        num_kv_heads=8,
        persistent=True,
        num_persistent=128,
    ),
    # A window equal to the keys still balances causal work.
    dict(sliding_window=512, persistent=True),
    # num_persistent not a multiple of chiplet_num_xcds blocks hq_minor_swz.
    dict(
        batch=4,
        seqlen_q=2048,
        seqlen_kv=64,
        num_query_heads=4,
        num_kv_heads=4,
        head_size=64,
        chiplet_num_xcds=4,
        persistent=True,
        num_persistent=1,
    ),
    # A moving bottom-right diagonal is not aligned causal.
    dict(causal_bottom_right=True, seqlen_q=256, seqlen_kv=1024),
)

_GENERATED_SEED = 2711
_GENERATED_COUNT = 400


def _near(rng: random.Random, value: int) -> int:
    """``value`` or one step either side of it: comparisons break at the edge."""
    return max(1, value + rng.choice((-1, 0, 0, 1)))


def _generated_spec(rng: random.Random) -> dict:
    """One spec drawn around the auto block-order thresholds (work vs 8*NP, per-kv
    work vs 2*NP, batch vs chiplet_num_xcds, the hq_minor_swz divisibility and
    query-block counts, window vs keys, the bottom-right diagonal)."""
    block_m = rng.choice((256, 256, 128))
    seqlen_q = block_m * rng.choice((1, 2, 3, 4, 8, 15, 16, 17, 32))
    seqlen_kv = 64 * rng.choice((1, 4, 8, 16, 32, 64))
    hkv = rng.choice((1, 2, 4, 8, 16))
    hq = hkv * rng.choice((1, 1, 2, 4))
    batch = rng.choice((1, 2, 3, 4, 7, 8, 9, 16, 32, 64))
    xcds = rng.choice((8, 8, 1, 2, 4))
    values = dict(
        batch=batch,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=rng.choice((128, 64)),
        block_m=block_m,
        chiplet_num_xcds=xcds,
        causal=rng.random() < 0.8,
    )
    nqb = -(-seqlen_q // block_m)
    if rng.random() < 0.3:
        values["sliding_window"] = rng.choice(
            (64, max(64, seqlen_kv - 64), seqlen_kv, seqlen_kv + 64)
        )
    if values["causal"] and seqlen_q <= seqlen_kv and rng.random() < 0.2:
        values["causal_bottom_right"] = True
    if rng.random() < 0.5:
        values["persistent"] = True
        work = nqb * hq * batch
        per_hkv = (hq // hkv) * nqb * batch
        values["num_persistent"] = rng.choice(
            (
                _near(rng, work // 8),
                _near(rng, per_hkv // 2),
                xcds * rng.choice((1, 2, 16, 32)),
                _near(rng, 256),
            )
        )
        values["interleave"] = rng.random() < 0.1
        if rng.random() < 0.15:
            values["persist_decode"] = rng.choice(sorted(PERSIST_DECODES))
    elif rng.random() < 0.15:
        values["nonpersist_decode"] = rng.choice(sorted(NONPERSIST_DECODES))
    return values


def _generated_cases() -> list[dict]:
    rng = random.Random(_GENERATED_SEED)
    return [_generated_spec(rng) for _ in range(_GENERATED_COUNT)]


# Hook tables: one per shipped subclass the C++ port serves. Each case depends on
# a hook answer of its class (a verdict, block order or name part the base hooks
# would give differently), or pins a boundary of one.
_G950 = Gfx950AttentionDenseSpec
_G942 = Gfx942AttentionDenseSpec
_HOOK_CASES: dict[type, tuple[dict, ...]] = {
    _G950: (
        dict(causal=False, sliding_window=128),  # supports_noncausal_window
        dict(ragged=True, seqlen_q=300, seqlen_kv=500, causal=False),  # cross-length
        dict(persistent=True, num_persistent=4, persist_decode="gqa_pair"),
        dict(persistent=True, num_persistent=8, persist_decode="gqa_pair_2phase"),
        # A lookahead rejects the pair decodes.
        dict(
            persistent=True, num_persistent=4, persist_decode="gqa_pair", right_bound=64
        ),
        dict(persist_decode="bogus"),  # the gfx950 decode set, in the reason
        # gfx950's persist set has no xcd_local: rejected where the base accepts.
        dict(persistent=True, num_persistent=256, persist_decode="xcd_local"),
        dict(lds_k_row_pad=16, lds_v_row_pad=16),  # layout parts; shape parts off
        dict(right_bound=64),  # band part
        dict(sliding_window=256, right_bound=64),  # band part with shape parts on
        # right_bound turns gfx950's _aligned_causal off, so the auto decodes fall
        # back to qb_major / qb_minor where the base hooks pick bt_hkv_minor.
        dict(
            seqlen_q=4096,
            seqlen_kv=4096,
            num_query_heads=16,
            num_kv_heads=16,
            right_bound=2,
        ),
        dict(
            persistent=True,
            seqlen_q=4096,
            seqlen_kv=4096,
            num_query_heads=16,
            num_kv_heads=16,
            right_bound=2,
        ),
        dict(persistent=True, num_persistent=256, wide_lds_dma=True, waves_per_eu=1),
        dict(emit_lse=True, pv_loop_order="k_major", lazy_rescale_threshold=4.0),
        dict(batch=0),  # preflight reason carries the gfx950 type name
        # Auto-decode boundaries (review, 10-29).
        dict(seqlen_q=512, seqlen_kv=512, sliding_window=512, persistent=True),
        dict(causal_bottom_right=True, seqlen_q=256, seqlen_kv=1024),
        # Runtime-shape paged: shape parts off, so no nb token.
        dict(paged=True, block_size=16, num_kv_blocks=64, sliding_window=256),
        # Paged varlen bottom-right shifts per sequence: shape parts off.
        dict(
            paged=True,
            varlen=True,
            batch=3,
            block_size=16,
            num_kv_blocks=64,
            causal_bottom_right=True,
            seqlen_q=256,
            seqlen_kv=1024,
        ),
    ),
    _G942: (
        {},  # runtime shape: head and shape parts off
        dict(ragged=True, seqlen_q=500, seqlen_kv=500),  # baked shape: parts on
        # gfx942's persist set has no gqa_pair*: rejected where the base accepts.
        dict(persistent=True, num_persistent=4, persist_decode="gqa_pair"),
        dict(persistent=True, num_persistent=8, persist_decode="gqa_pair_2phase"),
        dict(persistent=True, num_persistent=256, persist_decode="hq_minor_swz"),
        dict(persistent=True, num_persistent=256, persist_decode="xcd_local"),
        dict(persistent=True, num_persistent=304),
        dict(nonpersist_decode="bt_hkv_minor"),
        dict(causal=False, sliding_window=128),  # no noncausal window on gfx942
        dict(batch=0),  # preflight-only reject, with gfx942's validator
        # Runtime-shape paged: shape parts off, so no nb token.
        dict(paged=True, block_size=16, num_kv_blocks=64, sliding_window=256),
    ),
}

# Every per-class or per-spec answer the shared spec takes from its subclass.
# test_hook_tables_exercise_every_hook checks each one a class overrides.
_HOOKS = (
    "_supports_noncausal_window",
    "_supports_noncausal_cross_length_ragged",
    "supported_persist_decodes",
    "supported_nonpersist_decodes",
    "_aligned_causal",
    "_head_name_parts",
    "_shape_name_parts",
    "_layout_name_parts",
    "_band_name_parts",
    "_algorithm_name_parts",
    "_persist_decode_name_part",
)


def _field_names() -> list[str]:
    return [f.name for f in fields(AttentionDenseSpec)]


def _defaults() -> dict:
    """Every field that has a default, as rocke_attention_dense_spec_default()
    must produce it (the shape fields have none)."""
    return {
        f.name: f.default
        for f in fields(AttentionDenseSpec)
        if f.default is not MISSING
    }


def _spec_fields(overrides: dict) -> dict:
    spec = AttentionDenseSpec(**_BASE)
    values = {name: getattr(spec, name) for name in _field_names()}
    values.update(overrides)
    return values


def _unchecked(cls, values: dict):
    """A ``cls`` with ``values``, without running ``__post_init__``."""
    spec = object.__new__(cls)
    for name, value in values.items():
        object.__setattr__(spec, name, value)
    return spec


def _base_verdict(spec) -> tuple[bool, str]:
    """``AttentionDenseSpec.__post_init__`` on ``spec``, with ``spec``'s hooks."""
    try:
        AttentionDenseSpec.__post_init__(spec)
        return True, ""
    except ValueError as e:
        return False, str(e)


def _expect(spec) -> dict:
    """Every answer the C++ port must reproduce for ``spec``. ``kernel_name`` is the
    shared one: a subclass's own suffix (gfx942's) belongs to its own port."""
    valid, reason = _base_verdict(spec)
    preflight_ok, preflight_reason = check_dense_spec_preflight(spec)
    out = {
        "valid": valid,
        "reason": reason,
        "preflight_ok": bool(preflight_ok),
        "preflight_reason": preflight_reason,
    }
    if valid:
        out["kernel_name"] = AttentionDenseSpec.kernel_name(spec)
        out["num_waves"] = spec.num_waves
        out["num_queries_per_kv"] = spec.num_queries_per_kv
        out["resolved_persist_decode"] = spec.resolved_persist_decode
        out["resolved_nonpersist_decode"] = spec.resolved_nonpersist_decode
    return out


def _evaluate(values: dict) -> dict:
    return _expect(_unchecked(AttentionDenseSpec, values))


_NAME_PART_SLOTS = 8  # ROCKE_ATTENTION_DENSE_MAX_NAME_PARTS
_NAME_PART_CHARS = 31  # ROCKE_ATTENTION_DENSE_NAME_PART_CAP - 1


def _hook_spec(cls: type, overrides: dict):
    default = cls(**_BASE)
    values = {f.name: getattr(default, f.name) for f in fields(default)}
    values.update(overrides)
    return _unchecked(cls, values)


def _hooks(cls: type) -> dict:
    """The per-class answers the shared spec asks ``cls`` for."""
    spec = cls(**_BASE)
    return {
        "type_name": cls.__name__,
        "supports_noncausal_window": spec._supports_noncausal_window(),
        "supports_noncausal_cross_length_ragged": (
            spec._supports_noncausal_cross_length_ragged()
        ),
        "persist_decodes": sorted(spec.supported_persist_decodes()),
        "nonpersist_decodes": sorted(spec.supported_nonpersist_decodes()),
    }


def _lookahead(spec) -> bool:
    """The C ``lookahead`` argument: keys visible ahead of the diagonal (gfx950
    ``right_bound``). It must be exactly what turns ``_aligned_causal`` off."""
    lookahead = bool(getattr(spec, "right_bound", 0))
    base = AttentionDenseSpec._aligned_causal.fget(spec)
    assert spec._aligned_causal == (base and not lookahead), type(spec).__name__
    return lookahead


def _name_parts(spec) -> dict:
    """The spec's name-part hooks, in rocke_attention_dense_name_parts_t's shape."""
    head = spec._head_name_parts()
    shape = spec._shape_name_parts()
    # The C struct carries these two as on/off flags over the base tokens.
    assert head in ((), AttentionDenseSpec._head_name_parts(spec)), head
    assert shape in ((), AttentionDenseSpec._shape_name_parts(spec)), shape
    parts = {
        "head_parts": bool(head),
        "shape_parts": bool(shape),
        "layout": list(spec._layout_name_parts()),
        "band": list(spec._band_name_parts()),
        "algorithm": list(spec._algorithm_name_parts()),
        "persist_decode": spec._persist_decode_name_part() if spec.persistent else "",
        "nonpersist_decode": (
            NONPERSIST_DECODES[spec.resolved_nonpersist_decode].tag
            if not spec.persistent
            else ""
        ),
    }
    for key in ("layout", "band", "algorithm"):
        assert len(parts[key]) <= _NAME_PART_SLOTS, (key, parts[key])
        assert all(len(p) <= _NAME_PART_CHARS for p in parts[key]), parts[key]
    assert len(parts["persist_decode"]) <= _NAME_PART_CHARS
    assert len(parts["nonpersist_decode"]) <= _NAME_PART_CHARS
    return parts


def _record_hook_case(spec) -> dict:
    """What the C++ test reads for one hook case."""
    expect = _expect(spec)
    case = {
        "spec": {name: getattr(spec, name) for name in _field_names()},
        "lookahead": _lookahead(spec),
    }
    if expect["valid"]:
        case["name_parts"] = _name_parts(spec)
    case["expect"] = expect
    return case


def _full_verdict(cls: type, spec) -> tuple[bool, str]:
    try:
        cls.__post_init__(spec)
        return True, ""
    except ValueError as e:
        return False, str(e)


def _evaluate_hook_case(cls: type, overrides: dict) -> dict:
    spec = _hook_spec(cls, overrides)
    case = _record_hook_case(spec)
    # The C++ port has only the base checks, so it owes the class's verdict only
    # where the class's full validator gives the same one.
    expect = case["expect"]
    full = _full_verdict(cls, spec)
    assert full == (expect["valid"], expect["reason"]), (overrides, full, expect)
    return case


def _hook_table(cls: type) -> dict:
    return {
        "hooks": _hooks(cls),
        "cases": [_evaluate_hook_case(cls, c) for c in _HOOK_CASES[cls]],
    }


def _build() -> dict:
    base_cases = list(_CASES) + _generated_cases()
    return {
        "_comment": (
            "Generated by library/tests/test_attention_dense_spec_vectors.py "
            "--regenerate. Read by that test and by the C++ test "
            "rocke_attention_dense_spec. Do not edit by hand."
        ),
        "fields": _field_names(),
        "defaults": _defaults(),
        "tile_geometries": [
            [name, g["block_m"], g["block_n"]]
            for name, g in DENSE_TILE_GEOMETRIES.items()
        ],
        "generated": {"seed": _GENERATED_SEED, "count": _GENERATED_COUNT},
        "cases": [
            {"spec": _spec_fields(c), "expect": _evaluate(_spec_fields(c))}
            for c in base_cases
        ],
        "hook_tables": [_hook_table(cls) for cls in _HOOK_CASES],
    }


def _dump(data: dict) -> str:
    """One case per line: diffs stay readable and the file stays small."""
    lines = ["{"]
    items = list(data.items())
    for i, (key, value) in enumerate(items):
        tail = "," if i + 1 < len(items) else ""
        if key in ("cases", "signatures"):
            rows = [json.dumps(c, separators=(",", ":")) for c in value]
            lines.append(f' "{key}": [\n  ' + ",\n  ".join(rows) + f"\n ]{tail}")
        elif key == "hook_tables":
            tables = []
            for t in value:
                rows = [json.dumps(c, separators=(",", ":")) for c in t["cases"]]
                tables.append(
                    '  {"hooks": '
                    + json.dumps(t["hooks"], separators=(",", ":"))
                    + ',\n   "cases": [\n    '
                    + ",\n    ".join(rows)
                    + "\n   ]}"
                )
            lines.append(f' "{key}": [\n' + ",\n".join(tables) + f"\n ]{tail}")
        else:
            lines.append(f' "{key}": {json.dumps(value)}{tail}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _load() -> dict:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


_STALE = (
    "AttentionDenseSpec no longer matches {path}. If the Python change is intended: "
    "run `{rerecord}` from the rocke directory and the "
    "rocke_attention_dense_spec ctest. "
    "Mirror the change in the C++ port ({cpp}) only if a rule it mirrors changed; "
    "a subclass's name parts and hook answers are recorded C inputs."
)


def _stale(detail: str) -> str:
    return (
        _STALE.format(
            path=VECTORS.name, rerecord=rerecord_command(GOLDEN_NAME), cpp=CPP_MIRROR
        )
        + "\n"
        + detail
    )


def test_fields_match_the_dataclass():
    """A new or renamed spec field needs a new C++ struct field too."""
    recorded = _load()["fields"]
    assert recorded == _field_names(), _stale(
        f"recorded fields: {recorded}\ncurrent fields:  {_field_names()}"
    )


def test_defaults_and_tile_table_match_the_dataclass():
    """rocke_attention_dense_spec_default() and ROCKE_DENSE_TILE_GEOMETRIES are
    checked against these, so a changed Python default fails the C++ test."""
    recorded = _load()
    assert recorded["defaults"] == _defaults(), _stale(
        f"recorded defaults: {recorded['defaults']}\ncurrent: {_defaults()}"
    )
    tiles = [[n, g["block_m"], g["block_n"]] for n, g in DENSE_TILE_GEOMETRIES.items()]
    assert recorded["tile_geometries"] == tiles, _stale(
        f"recorded tiles: {recorded['tile_geometries']}\ncurrent: {tiles}"
    )


def test_every_case_matches_the_current_python():
    recorded = _load()
    assert recorded["generated"] == {
        "seed": _GENERATED_SEED,
        "count": _GENERATED_COUNT,
    }, _stale(f"recorded generator: {recorded['generated']}")
    defined = list(_CASES) + _generated_cases()
    cases = recorded["cases"]
    assert len(cases) == len(defined), _stale(
        f"{len(cases)} recorded cases, {len(defined)} defined"
    )
    for i, (case, overrides) in enumerate(zip(cases, defined)):
        assert case["spec"] == _spec_fields(overrides), _stale(f"case {i} spec moved")
        got = _evaluate(case["spec"])
        assert got == case["expect"], _stale(
            f"case {i} {case['spec']}\nrecorded: {case['expect']}\ncurrent:  {got}"
        )


def test_hook_tables_match_the_current_python():
    """Each class's hook answers and every hook case, as the generator records them."""
    tables = _load()["hook_tables"]
    assert [t["hooks"]["type_name"] for t in tables] == [
        c.__name__ for c in _HOOK_CASES
    ], _stale("hook table classes moved")
    for table, cls in zip(tables, _HOOK_CASES):
        assert table["hooks"] == _hooks(cls), _stale(
            f"recorded {cls.__name__} hooks: {table['hooks']}\n"
            f"current: {_hooks(cls)}"
        )
        assert len(table["cases"]) == len(_HOOK_CASES[cls]), _stale(
            f"{cls.__name__}: {len(table['cases'])} recorded hook cases, "
            f"{len(_HOOK_CASES[cls])} defined"
        )
        for i, (case, overrides) in enumerate(zip(table["cases"], _HOOK_CASES[cls])):
            got = _evaluate_hook_case(cls, overrides)
            assert got == case, _stale(
                f"{cls.__name__} hook case {i}\nrecorded: {case}\ncurrent:  {got}"
            )


def test_nb_name_token_follows_the_cache_key():
    """Python names ``nb`` when the cache key keeps ``num_kv_blocks``; the C port
    gates it on its shape parts instead, so both conditions must agree on every
    paged spec of each subclass, baked shape and runtime shape alike."""
    seen = set()
    for cls, overrides in _HOOK_CASES.items():
        # A partial Q tile keeps the paged shape baked.
        for extra in (*overrides, dict(ragged=True, seqlen_q=500)):
            kw = {**_BASE, **extra, "paged": True, "block_size": 16}
            kw.setdefault("num_kv_blocks", 64)
            try:
                spec = cls(**kw)
            except ValueError:
                continue
            baked = "num_kv_blocks" not in spec.runtime_param_fields
            assert baked == bool(spec._shape_name_parts()), (cls.__name__, extra)
            assert (f"_nb{spec.num_kv_blocks}_" in spec.kernel_name()) == baked
            seen.add(baked)
    assert seen == {True, False}


def _reject_sites() -> set:
    """(file, line) of every reject the C++ port mirrors.

    Statements a case must execute: each ``raise`` in
    ``AttentionDenseSpec.__post_init__``, every line of a reason builder it
    calls (``partial_tile_reason``, so each of its branches has a case), each
    ``return False, ...`` in ``check_dense_spec_preflight``, and each non-None
    return of a decode check (including a check's own ``return why``, so a
    check that shares ``_aligned_causal_error`` with another still needs its
    own case).

    The paged tile rejects (waves outside ``1..block_n``, page divisibility) live in
    ``paged_tile_check``, which ``__post_init__`` calls; its ``return False, ...``
    lines count as reject sites."""
    import ast

    import kernels.common._attention_dense_paged as paged_mod
    import kernels.common.attention_dense_decode as decode_mod
    import kernels.common.attention_dense_spec as spec_mod

    sites = set()
    for mod in (spec_mod, decode_mod, paged_mod):
        path = inspect.getsourcefile(mod)
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if mod is spec_mod and node.name == "__post_init__":
                sites |= {
                    (path, n.lineno) for n in ast.walk(node) if isinstance(n, ast.Raise)
                }
            elif mod is paged_mod and node.name == "paged_tile_check":
                sites |= {
                    (path, n.lineno)
                    for n in ast.walk(node)
                    if isinstance(n, ast.Return)
                    and isinstance(n.value, ast.Tuple)
                    and isinstance(n.value.elts[0], ast.Constant)
                    and n.value.elts[0].value is False
                }
            elif mod is spec_mod and node.name == "check_dense_spec_preflight":
                sites |= {
                    (path, n.lineno)
                    for n in ast.walk(node)
                    if isinstance(n, ast.Return)
                    and isinstance(n.value, ast.Tuple)
                    and isinstance(n.value.elts[0], ast.Constant)
                    and n.value.elts[0].value is False
                }
            elif mod is spec_mod and node.name == "partial_tile_reason":
                body = node.body[1:] if ast.get_docstring(node) else node.body
                sites |= {
                    (path, n.lineno)
                    for stmt in body
                    for n in ast.walk(stmt)
                    if hasattr(n, "lineno")
                }
            elif mod is decode_mod and node.name in ("check", "_aligned_causal_error"):
                sites |= {
                    (path, n.lineno)
                    for n in ast.walk(node)
                    if isinstance(n, ast.Return)
                    and n.value is not None
                    and not (
                        isinstance(n.value, ast.Constant) and n.value.value is None
                    )
                }
    return sites


def test_cases_reach_every_reject_site():
    """Every reject the C++ port mirrors is hit by some base case. A count would
    not notice a site that no case reaches. Reaching a site is necessary, not
    sufficient: a condition with several terms still needs a case each term
    decides on its own (as the varlen and paged pair-decode rows do)."""
    # Unreachable in both engines: __post_init__ already rejects any dtype other
    # than bf16 / fp16 before the paged block, so no spec reaches this re-check.
    # The C struct's ``paged`` and ``use_i64_kv_addr`` are bools, so the Python-only
    # type checks have no C counterpart.
    unreachable = (
        "paged not yet implemented for dtype",
        "paged must be a bool",
        "use_i64_kv_addr must be a bool",
    )
    all_sites = _reject_sites()
    sites = {
        (path, line)
        for path, line in all_sites
        # The reject's text: on its raise line, or on the next when it wraps.
        if not any(
            text
            in "\n".join(
                Path(path).read_text(encoding="utf-8").splitlines()[line - 1 : line + 1]
            )
            for text in unreachable
        )
    }
    hit = set()

    def tracer(frame, event, arg):
        key = (frame.f_code.co_filename, frame.f_lineno)
        if event == "line" and key in sites:
            hit.add(key)
        return tracer

    sys.settrace(tracer)
    try:
        for c in _load()["cases"]:
            _evaluate(c["spec"])
    finally:
        sys.settrace(None)
    missed = sorted(sites - hit)
    assert not missed, f"reject sites no case reaches: {missed}"


def test_cases_cover_every_reject_reason_and_valid_specs():
    """The C++ port is only checked where a case reaches; keep the table wide."""
    cases = _load()["cases"]
    rejects = {c["expect"]["reason"] for c in cases if not c["expect"]["valid"]}
    preflight = {
        c["expect"]["preflight_reason"]
        for c in cases
        if c["expect"]["valid"] and not c["expect"]["preflight_ok"]
    }
    valid = [c for c in cases if c["expect"]["preflight_ok"]]
    assert any("paged tile requires" in r for r in rejects)
    assert len(preflight) >= 4
    assert len(valid) >= 12
    persist_decodes = {c["expect"]["resolved_persist_decode"] for c in valid}
    assert persist_decodes == set(PERSIST_DECODES)
    nonpersist_decodes = {c["expect"]["resolved_nonpersist_decode"] for c in valid}
    assert nonpersist_decodes == set(NONPERSIST_DECODES)
    # The seeded slice alone must reach both answers of every auto policy, or it
    # is not exercising the thresholds it was drawn around.
    generated = [
        c
        for c in cases[len(_CASES) :]
        if c["expect"]["preflight_ok"]
        and c["spec"]["persist_decode"] == "auto"
        and c["spec"]["nonpersist_decode"] == "auto"
    ]
    for persistent, key, want in (
        (
            True,
            "resolved_persist_decode",
            {"qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz"},
        ),
        (
            False,
            "resolved_nonpersist_decode",
            {"qb_minor", "bt_hkv_minor", "hq_minor_swz"},
        ),
    ):
        got = {
            c["expect"][key] for c in generated if c["spec"]["persistent"] == persistent
        }
        assert got == want, (key, got)


def _hook_answer(owner, spec, hook: str):
    """``hook``'s answer for ``spec``, using ``owner``'s implementation of it."""
    attr = inspect.getattr_static(owner, hook)
    if isinstance(attr, property):
        return attr.fget(spec)
    if isinstance(attr, classmethod):
        return attr.__func__(type(spec))
    return attr(spec)


def _answers(cls: type, overrides: dict) -> tuple:
    """Everything recorded for a hook case except ``lookahead``: what the C++ test
    compares once a port has taken a hook from the base class instead."""
    spec = _hook_spec(cls, overrides)
    expect = _expect(spec)
    return expect, _name_parts(spec) if expect["valid"] else None


def test_hook_tables_exercise_every_hook():
    """Every hook a class overrides must answer differently from the base on some
    recorded spec, and reverting it to the base must change a recorded answer: a
    port that ignores the hook (uses the base answer) then fails the C++ test.
    The one exemption is a per-class override that returns the base answer
    outright (gfx950's persist-decode set): there is nothing to tell apart."""
    for cls, table in _HOOK_CASES.items():
        specs = [_hook_spec(cls, c) for c in table]
        specs = [s for s in specs if _base_verdict(s)[0]]
        for hook in _HOOKS:
            mine = inspect.getattr_static(cls, hook)
            base = inspect.getattr_static(AttentionDenseSpec, hook)
            if mine is base:
                continue
            live = any(
                _hook_answer(cls, s, hook) != _hook_answer(AttentionDenseSpec, s, hook)
                for s in specs
            )
            if not live and isinstance(mine, classmethod):
                continue
            assert live, f"{cls.__name__}.{hook}: no recorded spec where it differs"
            # Same class name, so preflight reasons only move if the hook does.
            reverted = type(cls.__name__, (cls,), {hook: base})
            assert any(
                _answers(cls, c) != _answers(reverted, c) for c in table
            ), f"{cls.__name__}.{hook} differs from the base but no case pins it"


# Concrete gfx950 coverage is deliberately separate from the shared hook tables:
# those tables supply recorded hooks, whereas this table supplies only raw spec
# inputs and requires the native implementation to derive every gfx950 answer.
# Domain: annotations' int32/bool/double/optional-string values, not arbitrary
# Python objects accepted through numeric coercion. In particular a float knob
# is recorded as a float, even when integral; None stays distinct from a default.
GFX950_VECTORS = VECTORS.with_name("attention_dense_gfx950_spec_vectors.json")
_GFX950_SEED = 2711
_GFX950_COUNT = 192


def _gfx950_persist_decodes():
    """The persist orders gfx950's spec accepts, in registry order (the shared
    registry also holds gfx942's xcd_local)."""
    accepted = _G950.supported_persist_decodes()
    return [d for d in PERSIST_DECODES if d in accepted]


def _gfx950_cases():
    cases = [dict(c) for c in _CASES if all(v is not None for v in c.values())]
    cases += [
        {},
        dict(arch="gfx942"),
        dict(arch="gfx942", lds_num_buffers=3),
        dict(lds_v_row_pad=-8),
        dict(lds_v_row_pad=4),
        dict(lds_k_row_pad=-8),
        dict(lds_k_row_pad=4),
        dict(lds_num_buffers=1),
        dict(lds_num_buffers=3),
        dict(lds_num_buffers=3, right_bound=-1),
        dict(dtype="bad", lds_num_buffers=3),
        dict(block_m=64, kv_segments=0),
        dict(lds_k_row_pad=1024, kv_segments=0),
        dict(lazy_rescale_threshold=0.0),
        dict(lazy_rescale_threshold=8.000000000000002),
        dict(exp_per_pv_step=0),
        dict(exp_per_pv_step=-1),
        dict(pv_priority=-1),
        dict(pv_priority=4),
        dict(pv_sched_fence_mask=-1),
        dict(pv_sched_fence_mask=2048),
        dict(pv_sched_group_ds_read=0),
        dict(iglp_mode=2),
        dict(pv_loop_order="it's"),
        dict(pv_loop_order='x"y'),
        dict(pv_loop_order="x" * 700),
        dict(o_store_width=0),
        dict(o_store_width=8),
        dict(dtype="fp16", o_store_width=2),
        dict(iglp_mode=0),
        dict(iglp_mode=1, pv_sched_fence=False),
        dict(right_bound=-1),
        dict(right_bound=1, causal=False),
        dict(right_bound=1, causal_bottom_right=True),
        dict(
            right_bound=1,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
        ),
        dict(right_bound=1, varlen=True),
        dict(right_bound=2147483647),
        dict(right_bound=1 << 30),
        dict(right_bound=(1 << 30) - 1),
        dict(
            paged=True,
            causal=False,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
        ),
        dict(
            causal_bottom_right=True,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
        ),
        dict(causal_bottom_right=True, persistent=True),
        dict(causal_bottom_right=True, sliding_window=128),
        dict(causal_bottom_right=True, varlen=True),
        dict(wide_lds_dma=True),
        dict(wide_lds_dma=True, persistent=True, head_size=64),
        dict(wide_lds_dma=True, persistent=True, block_n=128),
        *[
            dict(wide_lds_dma=True, persistent=True, **{k: True})
            for k in ("ragged", "varlen", "paged")
        ],
        *[
            dict(wide_lds_dma=True, persistent=True, **{k: 0})
            for k in ("lds_k_group_pad", "lds_k_row_pad", "lds_v_row_pad")
        ],
        dict(wide_lds_dma=True, persistent=True),
        dict(lds_k_row_pad=0, lds_v_row_pad=64, block_n=128),
        dict(lds_k_row_pad=8, lds_v_row_pad=64, block_n=128),
        dict(block_n=256),
        dict(block_m=64),
        *[dict(kv_segments=s) for s in (0, 1, 3, 64, 65)],
        *[
            dict(kv_segments=3, **{k: v})
            for k, v in (
                ("persistent", True),
                ("sliding_window", 128),
                ("use_sinks", True),
                ("emit_lse", True),
                ("ragged", True),
                ("varlen", True),
                ("paged", True),
            )
        ],
        dict(
            kv_segments=3,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
        ),
        dict(kv_segments=64, seqlen_q=32768),
        dict(kv_segments=64, seqlen_q=32512),
        # Ragged Q/O cap is BYTES, independently of KV element bound.
        dict(ragged=True, seqlen_q=524287, num_query_heads=16, num_kv_heads=1),
        dict(ragged=True, seqlen_q=524288, num_query_heads=16, num_kv_heads=1),
        # Constructor/support pass; the decode's gqa*Hq bound reaches 2**30.
        *[
            dict(
                persistent=True,
                persist_decode="bt_hkv_minor",
                seqlen_q=256,
                num_query_heads=h,
                num_kv_heads=1,
                head_size=64,
                seqlen_kv=64,
            )
            for h in (32767, 32768)
        ],
    ]
    # Only K/V storage changes: compare the pointer/scale ABI for each compute
    # dtype, and put both a nondefault BM and a layout suffix after its name tag.
    fp8 = dict(kv_storage_dtype="fp8e4m3")
    for dtype in ("bf16", "fp16"):
        for storage in (None, "fp8e4m3"):
            cases.append(
                dict(
                    dtype=dtype, kv_storage_dtype=storage, block_m=128, lds_k_row_pad=0
                )
            )
    cases += [
        dict(kv_storage_dtype=""),
        dict(kv_storage_dtype="fp16", lds_v_row_pad=-8),  # storage before arch knobs
        dict(dtype="bad", kv_storage_dtype="fp16"),  # base before storage
        *[
            dict(fp8, **{k: True})
            for k in ("persistent", "ragged", "varlen", "use_sinks")
        ],
        # With BM256, threads*8=4096: D64*BN32 falls short; BN64 fits exactly.
        dict(fp8, head_size=64, block_n=32),
        dict(fp8, head_size=64, block_n=64),
        dict(fp8, head_size=64, block_n=32, kv_segments=0),
        # Both pass construction: segment and tile checks must each precede sinks.
        dict(fp8, use_sinks=True, kv_segments=0),
        dict(fp8, use_sinks=True, head_size=64, block_n=32),
        # Two K/V heads of D128: 2^22 rows reach 2 GiB only at two bytes;
        # 2^23 rows reach it even at one. Keep Q/O small throughout.
        dict(seqlen_kv=1 << 22),
        dict(fp8, seqlen_kv=1 << 22),
        dict(fp8, seqlen_kv=1 << 23),
        # The additive bias runs on the grid body only, and not with paged K/V, a
        # KV split or fp8 K/V: one case per refusal, and the plain bias spec.
        dict(use_additive_bias=True),
        *[
            dict(use_additive_bias=True, **extra)
            for extra in (
                dict(persistent=True),
                dict(paged=True, block_size=16, num_kv_blocks=64),
                dict(kv_segments=2),
                fp8,
            )
        ],
        # Physical cache (16 rows/block), not logical sequence length. At
        # 2^18 blocks only fp8 gets as far as the concrete paged rejection.
        dict(paged=True, block_size=16, num_kv_blocks=1 << 18),
        dict(fp8, paged=True, block_size=16, num_kv_blocks=1 << 18),
        dict(fp8, paged=True, block_size=16, num_kv_blocks=1 << 19),
        # Plain causal D64: accepted page sizes beyond the minimum of 16.
        *[
            dict(paged=True, head_size=64, block_size=n, num_kv_blocks=32)
            for n in (32, 64)
        ],
    ]
    for persistent, decodes in (
        (True, _gfx950_persist_decodes()),
        (False, NONPERSIST_DECODES),
    ):
        for decode in decodes:
            cases.append(
                dict(
                    persistent=persistent,
                    num_persistent=8,
                    **{
                        (
                            "persist_decode" if persistent else "nonpersist_decode"
                        ): decode
                    },
                )
            )
    for key, values in {
        "exp_per_pv_step": (None, 1, 2, 4),
        "pv_sched_fence": (None, False, True),
        "pv_sched_group_template": (None, False, True),
        "iglp_mode": (None, -1),
        "pv_loop_order": (None, "d_major", "k_major"),
        "lazy_rescale_threshold": (8.0, 1.0, 1e-7, 0.0001, 7.999999999999999),
        "use_exp2_fast": (False,),
        "partial_vmcnt_prefetch": (False,),
        "causal_diag_split": (False,),
        "pv_priority": (0, 3),
        "pv_sched_fence_mask": (0, 2047),
        "pv_sched_group_ds_read": (1, 3),
        "o_store_width": (1, 2),
        "scalar_dma_offset": (True,),
        "scalar_mask_key": (True,),
    }.items():
        cases.extend({key: v} for v in values)
    cases += [
        dict(scalar_dma_offset=True, paged=True, block_size=16, num_kv_blocks=64),
        dict(
            scalar_mask_key=True,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            varlen=True,
            batch=2,
        ),
        dict(
            scalar_mask_key=True,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            varlen=True,
            batch=2,
            causal_bottom_right=True,
        ),
        dict(
            scalar_dma_offset=True,
            persistent=True,
            num_persistent=16,
            wide_lds_dma=True,
        ),
        dict(scalar_dma_offset=True, kv_storage_dtype="fp8e4m3"),
        # Paged cohort: per-sequence lengths, the runtime-shape rule, the
        # kernarg ABI (cu_seqlens_q only, num_kv_blocks) and the name tokens.
        dict(paged=True, block_size=16, num_kv_blocks=64),
        dict(paged=True, block_size=64, num_kv_blocks=64, seqlen_q=300, seqlen_kv=300),
        dict(paged=True, block_size=16, num_kv_blocks=64, ragged=True),
        dict(paged=True, block_size=16, num_kv_blocks=64, batch=2),
        dict(paged=True, varlen=True, block_size=16, num_kv_blocks=64, batch=2),
        dict(paged=True, varlen=True, block_size=64, num_kv_blocks=64, batch=3),
        dict(paged=True, varlen=True, block_size=16, num_kv_blocks=64, batch=1),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            num_query_heads=6,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            head_size=64,
        ),
        dict(paged=True, varlen=True, block_size=16, num_kv_blocks=64, causal=True),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            use_sinks=True,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            emit_lse=True,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            causal=True,
            causal_bottom_right=True,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            causal=True,
            causal_bottom_right=True,
            persistent=True,
            num_persistent=16,
        ),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            causal=True,
            causal_bottom_right=True,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            causal=True,
            sliding_window=128,
        ),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=64,
            batch=2,
            persistent=True,
            num_persistent=16,
        ),
        # Contiguous varlen with the per-sequence bottom-right diagonal.
        dict(varlen=True, causal=True, causal_bottom_right=True, batch=2),
        dict(varlen=True, causal=True, causal_bottom_right=True, seqlen_q=256),
        dict(varlen=True, use_sinks=True, batch=2),
        dict(
            varlen=True,
            causal=True,
            causal_bottom_right=True,
            persistent=True,
            num_persistent=16,
        ),
        dict(varlen=True, causal=True, causal_bottom_right=True, sliding_window=128),
        # wide_lds_dma admits paged K/V whose page holds a whole KV tile.
        dict(
            persistent=True,
            num_persistent=16,
            wide_lds_dma=True,
            lds_v_row_pad=32,
            paged=True,
            block_size=64,
            num_kv_blocks=64,
        ),
        dict(
            persistent=True,
            num_persistent=16,
            wide_lds_dma=True,
            lds_v_row_pad=32,
            paged=True,
            block_size=128,
            num_kv_blocks=64,
        ),
        dict(
            persistent=True,
            num_persistent=16,
            wide_lds_dma=True,
            lds_v_row_pad=32,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
        ),
        dict(
            persistent=True,
            num_persistent=16,
            wide_lds_dma=True,
            lds_v_row_pad=32,
            paged=True,
            varlen=True,
            block_size=64,
            num_kv_blocks=64,
        ),
        # use_i64_kv_addr: name token, runtime args and the cache-size refusal.
        dict(paged=True, block_size=16, num_kv_blocks=1 << 20, use_i64_kv_addr=True),
        dict(
            paged=True,
            varlen=True,
            block_size=16,
            num_kv_blocks=1 << 20,
            use_i64_kv_addr=True,
            batch=2,
        ),
        dict(paged=True, block_size=16, num_kv_blocks=1 << 20),
        dict(paged=True, block_size=16, num_kv_blocks=64, use_i64_kv_addr=True),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            use_i64_kv_addr=True,
            ragged=True,
        ),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=1 << 20,
            use_i64_kv_addr=True,
            persistent=True,
            num_persistent=16,
        ),
        dict(use_i64_kv_addr=True),
        # scalar_dma_offset i32 soff_bytes prefetch headroom boundary:
        # D=64, Hkv=1, bf16 (128 B/row), block_n=64 => 2*block_n = 128 rows headroom.
        # 16777088 + 128 = 16777216 = 2^31 / 128 -> refused (catches > and 1*block_n);
        # 16777024 + 128 = 16777152 < 16777216 -> admitted.
        dict(
            scalar_dma_offset=True,
            batch=1,
            head_size=64,
            num_kv_heads=1,
            dtype="bf16",
            block_n=64,
            seqlen_kv=16_777_088,
        ),
        dict(
            scalar_dma_offset=True,
            batch=1,
            head_size=64,
            num_kv_heads=1,
            dtype="bf16",
            block_n=64,
            seqlen_kv=16_777_024,
        ),
    ]
    for dtype in ("bf16", "fp16"):
        for d in (64, 128):
            for bm in (128, 256):
                for mode in (
                    {},
                    dict(paged=True, block_size=16, num_kv_blocks=64),
                    dict(
                        paged=True, block_size=16, num_kv_blocks=64, sliding_window=128
                    ),
                    dict(varlen=True),
                    dict(use_sinks=True, emit_lse=True),
                    dict(varlen=True, emit_lse=True),
                    dict(varlen=True, use_sinks=True, emit_lse=True),
                ):
                    cases.append(dict(dtype=dtype, head_size=d, block_m=bm, **mode))
    rng = random.Random(_GFX950_SEED)
    for _ in range(_GFX950_COUNT):
        cases.append(
            dict(
                batch=rng.choice((1, 2, 16, 128)),
                seqlen_q=rng.choice((256, 512, 768, 4096)),
                seqlen_kv=rng.choice((512, 1024, 4096)),
                dtype=rng.choice(("bf16", "fp16")),
                head_size=rng.choice((64, 128)),
                block_m=rng.choice((128, 256)),
                block_n=rng.choice((32, 64, 128, 256)),
                persistent=rng.choice((False, True)),
                num_persistent=rng.choice((8, 128, 256)),
                right_bound=rng.choice((0, 1, 128)),
                lazy_rescale_threshold=rng.choice((8.0, 4.0, 0.125)),
                pv_loop_order=rng.choice((None, "d_major", "k_major")),
            )
        )
    return cases


def _gfx950_spec(overrides):
    spec = object.__new__(Gfx950AttentionDenseSpec)
    for f in fields(Gfx950AttentionDenseSpec):
        value = overrides.get(f.name, _BASE.get(f.name, f.default))
        object.__setattr__(spec, f.name, value)
    return spec


def _gfx950_expect(spec, arch="gfx950"):
    from kernels.gfx950 import attention_dense as gfx

    try:
        spec.__post_init__()
        valid, reason = True, ""
    except ValueError as e:
        valid, reason = False, str(e)
    ok, why = gfx.supports_attention_dense(spec, arch=arch)
    result = dict(
        valid=valid,
        reason=reason,
        supports=ok,
        supports_reason=why,
        kv_elem_bytes=spec.kv_elem_bytes,
    )
    if not ok:
        return result
    result.update(
        resolved_exp_per_pv_step=spec.resolved_exp_per_pv_step(),
        resolved_pv_sched_fence=spec.resolved_pv_sched_fence(),
        resolved_pv_sched_group_template=spec.resolved_pv_sched_group_template(),
        resolved_iglp_mode=spec.resolved_iglp_mode(),
        resolved_pv_loop_order=spec.resolved_pv_loop_order(),
        resolved_persist_decode=spec.resolved_persist_decode,
        resolved_nonpersist_decode=spec.resolved_nonpersist_decode,
        runtime_shape=spec.runtime_shape,
        runtime_param_fields=list(spec.runtime_param_fields),
        shape_kernarg_fields=list(gfx._shape_kernarg_fields(spec)),
        kernel_name=spec.kernel_name(),
        name_parts=_name_parts(spec),
        lds_bytes=gfx.gfx950_dense_static_lds_bytes(
            head_size=spec.head_size,
            block_n=spec.block_n,
            k_row_pad=spec.lds_k_row_pad,
            v_row_pad=spec.lds_v_row_pad,
            k_group_pad=spec.lds_k_group_pad,
            wide_lds_dma=spec.wide_lds_dma,
        ),
        grid=list(gfx.attention_dense_grid(spec)),
        block=list(gfx.attention_dense_block(spec)),
        signature=gfx.attention_dense_signature(spec),
    )
    try:
        result["runtime_args"] = list(
            map(list, gfx.attention_dense_runtime_args(spec).items())
        )
        result["runtime_args_reason"] = ""
    except ValueError as e:
        result["runtime_args"] = None
        result["runtime_args_reason"] = str(e)
    return result


def _gfx950_build():
    from kernels.gfx950.attention_dense import gfx950_dense_tile_legality

    cases = []
    signatures = []  # First occurrence fixes the index; preserve argument order.
    for raw in _gfx950_cases():
        overrides = dict(raw)
        arch = overrides.pop("arch", "gfx950")
        expect = _gfx950_expect(_gfx950_spec(overrides), arch)
        if "signature" in expect:
            signature = expect.pop("signature")
            if signature not in signatures:
                signatures.append(signature)
            expect["signature_id"] = signatures.index(signature)
        cases.append(dict(spec=overrides, arch=arch, expect=expect))
    return {
        "_comment": "Generated with --regenerate; concrete gfx950 declared-type C contract. "
        "int32/bool/double/optional-string only, no Python numeric-kind coercion.",
        "fields": [f.name for f in fields(Gfx950AttentionDenseSpec)],
        "defaults": {
            f.name: f.default
            for f in fields(Gfx950AttentionDenseSpec)
            if f.default is not MISSING
        },
        "tile_legality": {
            str(d): list(map(list, gfx950_dense_tile_legality(head_size=d)))
            for d in (0, 64, 128)
        },
        "generated": {"seed": _GFX950_SEED, "count": _GFX950_COUNT},
        "base": _BASE,
        "signatures": signatures,
        "cases": cases,
    }


def test_gfx950_contract_matches_current_python():
    recorded = json.loads(GFX950_VECTORS.read_text(encoding="utf-8"))
    current = stamp_fingerprint(_gfx950_build())
    assert recorded == current, (
        f"gfx950 native contract drift: review, then run `{rerecord_command(GOLDEN_NAME)}` "
        "from the rocke directory and rerun rocke_attention_dense_gfx950_spec"
    )


def test_gfx950_vectors_cover_host_boundaries():
    """Keep important consumer paths represented, not just the table's size."""
    data = json.loads(GFX950_VECTORS.read_text(encoding="utf-8"))
    cases = [
        dict(c, spec={**data["defaults"], **data["base"], **c["spec"]})
        for c in data["cases"]
    ]
    supported = [c for c in cases if c["expect"]["supports"]]
    for persistent, key, decodes in (
        (True, "resolved_persist_decode", _gfx950_persist_decodes()),
        (False, "resolved_nonpersist_decode", NONPERSIST_DECODES),
    ):
        got = {
            c["expect"][key] for c in supported if c["spec"]["persistent"] == persistent
        }
        assert got == set(decodes)
    assert any(not c["expect"]["valid"] for c in cases)
    assert any(c["expect"]["valid"] and not c["expect"]["supports"] for c in cases)
    assert any(c["expect"]["runtime_args"] is None for c in supported)
    assert any(c["spec"]["wide_lds_dma"] for c in supported)
    assert any(c["expect"]["lds_bytes"] == 163840 for c in supported)
    assert any("static LDS" in (c["expect"]["supports_reason"] or "") for c in cases)
    assert any(
        "scalar_dma_offset soff_bytes limit" in (c["expect"]["supports_reason"] or "")
        for c in cases
    )
    assert any(
        c["spec"]["scalar_dma_offset"]
        and c["spec"]["seqlen_kv"] == 16_777_024
        and c["expect"]["supports"]
        for c in cases
    )
    assert {c["spec"]["kv_segments"] for c in supported} >= {1, 3, 64}
    assert {c["spec"]["dtype"] for c in supported} == {"bf16", "fp16"}
    assert {c["spec"]["head_size"] for c in supported} == {64, 128}
    assert {c["spec"]["block_m"] for c in supported} == {128, 256}
    assert any(c["spec"]["paged"] and c["spec"]["sliding_window"] for c in supported)
    assert any(c["spec"]["varlen"] and c["spec"]["emit_lse"] for c in supported)
    assert any(c["spec"]["use_sinks"] and c["spec"]["emit_lse"] for c in supported)
    assert any(
        c["spec"]["varlen"] and c["spec"]["use_sinks"] and c["expect"]["supports"]
        for c in cases
    )
    assert any(
        c["spec"]["paged"]
        and c["spec"]["varlen"]
        and c["spec"]["emit_lse"]
        and "emit_lse is not yet supported with paged varlen"
        in (c["expect"]["reason"] or "")
        for c in cases
    )
    assert any(
        c["spec"]["varlen"]
        and c["spec"]["causal_bottom_right"]
        and not c["spec"]["paged"]
        and c["expect"]["supports"]
        for c in cases
    )
    scalar_mask_paged_varlen = [
        c
        for c in cases
        if c["spec"]["scalar_mask_key"] and c["spec"]["paged"] and c["spec"]["varlen"]
    ]
    assert any(
        not c["spec"]["causal_bottom_right"]
        and "scalar_mask_key is not supported with top-left causal paged varlen"
        in (c["expect"]["reason"] or "")
        for c in scalar_mask_paged_varlen
    )
    assert any(
        c["spec"]["causal_bottom_right"] and c["expect"]["supports"]
        for c in scalar_mask_paged_varlen
    )
    paged_varlen = [
        c
        for c in supported
        if c["spec"]["paged"] and c["spec"]["varlen"] and not c["spec"]["persistent"]
    ]
    assert paged_varlen
    for c in paged_varlen:
        assert c["expect"]["runtime_param_fields"][-1] == "num_kv_blocks"
        assert not any("nb" == n[:2] for n in c["expect"]["kernel_name"].split("_"))
    assert any(c["spec"]["wide_lds_dma"] and c["spec"]["paged"] for c in supported)
    assert any(
        c["spec"]["wide_lds_dma"]
        and c["spec"]["paged"]
        and "requires block_size >= block_n" in (c["expect"]["reason"] or "")
        for c in cases
    )
    assert any(
        c["spec"]["use_i64_kv_addr"]
        and "_i64kv_" in c["expect"]["kernel_name"]
        and "num_kv_blocks" in c["expect"]["runtime_param_fields"]
        for c in supported
    )
    # Resolved behavior alone does not identify a binary: explicit default knobs
    # have distinct raw repr hashes even when they resolve to the same policy.
    default = _gfx950_spec({})
    raw_default = {f.name: getattr(default, f.name) for f in fields(default)}
    pairs = [
        c
        for c in supported
        if all(
            c["spec"][k] == v for k, v in raw_default.items() if k != "pv_loop_order"
        )
    ]
    names = {c["spec"]["pv_loop_order"]: c["expect"]["kernel_name"] for c in pairs}
    assert names[None] != names["d_major"]


GFX942_VECTORS = VECTORS.with_name("attention_dense_gfx942_spec_vectors.json")
_GFX942_SEED = 2710
_GFX942_COUNT = 192


def _gfx942_manual_cases():
    cases = [dict(c) for c in _CASES if all(v is not None for v in c.values())]
    cases += [
        {},
        dict(arch="gfx950"),
        dict(arch="gfx950", lds_num_buffers=3),
        dict(causal_bottom_right=True, sliding_window=128),
        dict(dtype="fp8e4m3"),
        dict(head_size=256),
        dict(varlen=True),
        dict(ragged=True, seqlen_q=500),
        dict(ragged=True, seqlen_kv=500),
        dict(ragged=True),
        dict(use_additive_bias=True, kv_segments=2),
        dict(
            use_additive_bias=True,
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
        ),
        dict(use_additive_bias=True, persistent=True, lds_num_buffers=2),
        dict(use_additive_bias=True, persistent=True, v_reg_prefetch=True),
        dict(use_additive_bias=False, use_bias_x4=True),
        dict(use_additive_bias=False, use_bias_x4=False),
        dict(use_additive_bias=True),
        dict(use_additive_bias=True, use_bias_x4=False),
        dict(use_additive_bias=True, use_bias_x4=True),
        dict(use_additive_bias=True, persistent=True, num_persistent=304),
        dict(use_additive_bias=True, head_size=64, dtype="fp16", causal=False),
        dict(block_m=0),
        dict(block_m=48),
        dict(block_m=544),
        dict(seqlen_q=384, block_m=256),
        dict(lds_row_pad=-4),
        dict(lds_row_pad=2),
        dict(lds_row_pad=0),
        dict(lds_row_pad=16),
        dict(v_row_pad=-4),
        dict(v_row_pad=2),
        dict(v_row_pad=8, use_v_swizzle=False),
        dict(v_row_pad=8, use_v_swizzle=True),
        dict(v_row_pad=0, block_n=32, use_v_swizzle=True),
        dict(v_row_pad=32, block_n=32),
        dict(waves_per_eu=0),
        dict(waves_per_eu=-1),
        dict(waves_per_eu=4),
        dict(head_size=64, use_cfvst=True),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
            use_cfvst=True,
        ),
        dict(use_cfvst=False),
        dict(use_cfvst=False, use_v_swizzle=True),
        dict(head_size=64, use_v_swizzle=True),
        dict(use_v_swizzle=False),
        dict(use_exp2_fast=True),
        dict(use_exp2_fast=False, persistent=True),
        dict(lds_num_buffers=0),
        dict(lds_num_buffers=3),
        dict(lds_num_buffers=2),
        dict(v_reg_prefetch=True),
        dict(lds_num_buffers=2, persistent=True, dtype="fp16"),
        dict(lds_num_buffers=2, persistent=True, head_size=64),
        dict(lds_num_buffers=2, persistent=True, causal=False),
        dict(lds_num_buffers=2, persistent=True, causal_bottom_right=True),
        dict(lds_num_buffers=2, persistent=True, sliding_window=128),
        dict(lds_num_buffers=2, persistent=True, use_sinks=True),
        dict(lds_num_buffers=2, persistent=True, use_cfvst=False),
        dict(lds_num_buffers=2, persistent=True, block_n=32),
        dict(lds_num_buffers=2, persistent=True, num_persistent=304),
        dict(v_reg_prefetch=True, persistent=True, num_persistent=304),
        dict(
            lds_num_buffers=2,
            v_reg_prefetch=True,
            persistent=True,
            num_persistent=304,
            causal_diag_split=True,
            emit_lse=True,
        ),
        dict(iglp_mode=-1),
        dict(iglp_mode=2),
        dict(iglp_mode=1),
        dict(iglp=True),
        dict(iglp=True, iglp_mode=1),
        dict(pv_loop_order="it's"),
        dict(pv_loop_order='x"y'),
        dict(pv_loop_order="x" * 700),
        dict(pv_loop_order="k_major"),
        dict(o_store_width=0),
        dict(o_store_width=8),
        dict(dtype="fp16", o_store_width=2),
        dict(dtype="bf16", o_store_width=1),
        dict(dtype="bf16", o_store_width=2),
        dict(pv_priority=-1),
        dict(pv_priority=4),
        dict(pv_priority=2),
        dict(pv_sched_fence_mask=-1),
        dict(pv_sched_fence_mask=0x800),
        dict(pv_sched_fence_mask=0x7FF),
        dict(pv_sched_fence_mask=0x10, iglp=True),
        dict(window_wave_skip=True),
        dict(window_wave_skip=True, causal=False, sliding_window=128),
        dict(window_wave_skip=True, sliding_window=128),
        dict(causal_diag_split=True, causal=False),
        dict(causal_diag_split=True, sliding_window=128),
        dict(causal_diag_split=True),
        dict(causal_diag_split=True, causal_bottom_right=True),
        *[dict(kv_segments=s) for s in (0, 1, 3, 64, 65)],
        *[
            dict(kv_segments=3, **{k: v})
            for k, v in (
                ("persistent", True),
                ("sliding_window", 128),
                ("use_sinks", True),
                ("emit_lse", True),
                ("use_additive_bias", True),
            )
        ],
        # Divisibility & CFVST block count & LDS capacity gates.
        dict(block_m=256, block_n=32, head_size=64),
        dict(block_m=512, block_n=32, head_size=128),
        dict(block_m=128, block_n=32, head_size=128),
        dict(block_n=256, head_size=128),
        dict(block_n=128, head_size=128, lds_row_pad=64),
        dict(block_n=128, head_size=64, lds_k_group_pad=0),
        dict(block_n=128, head_size=64, lds_k_group_pad=8),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=128,
            dtype="fp16",
        ),
        dict(
            paged=True,
            block_size=16,
            num_kv_blocks=64,
            sliding_window=0,
            dtype="bf16",
            head_size=64,
            block_m=64,
        ),
        dict(use_sinks=True, emit_lse=True, sliding_window=128),
        dict(use_sinks=True, emit_lse=True, persistent=True, num_persistent=304),
        dict(persistent=True, persist_decode="gqa_pair"),
        dict(persistent=True, persist_decode="gqa_pair_2phase"),
        dict(persistent=True, persist_decode="hq_minor_swz", num_persistent=304),
        dict(persistent=True, persist_decode="hkv_major", num_persistent=304),
        dict(persistent=True, persist_decode="bt_hkv_minor", num_persistent=304),
        dict(persistent=True, persist_decode="qb_major", num_persistent=304),
        dict(persistent=True, persist_decode="xcd_local", num_persistent=304),
        dict(
            persistent=True,
            persist_decode="xcd_local",
            num_persistent=304,
            num_query_heads=12,
            num_kv_heads=4,
        ),
        # Opt-in qk_lookahead: valid spec (64 KiB LDS) + each support refusal class.
        dict(
            persistent=True,
            persist_decode="xcd_local",
            num_persistent=304,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            qk_lookahead=True,
        ),
        dict(qk_lookahead=True),
        dict(
            persistent=True,
            num_persistent=304,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=8,
            qk_lookahead=True,
        ),
        dict(
            persistent=True,
            num_persistent=304,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            waves_per_eu=4,
            qk_lookahead=True,
        ),
        dict(
            persistent=True,
            num_persistent=304,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            iglp=True,
            qk_lookahead=True,
        ),
        dict(
            persistent=True,
            num_persistent=304,
            block_m=128,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            qk_lookahead=True,
        ),
        dict(
            persistent=True,
            num_persistent=304,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            o_store_width=2,
            qk_lookahead=True,
        ),
        # fp8 KV cache on gfx942: valid D64/D128 + constructor/support refusals.
        dict(head_size=64, kv_storage_dtype="fp8e4m3"),
        dict(use_cfvst=False, kv_storage_dtype="fp8e4m3"),
        dict(kv_storage_dtype="fp8e5m2"),
        dict(kv_storage_dtype="fp8e4m3"),
        dict(kv_storage_dtype="fp8e4m3", persistent=True, num_persistent=304),
        dict(
            kv_storage_dtype="fp8e4m3",
            paged=True,
            block_size=16,
            num_kv_blocks=64,
        ),
        dict(kv_storage_dtype="fp8e4m3", ragged=True),
        dict(kv_storage_dtype="fp8e4m3", varlen=True),
        dict(head_size=64, kv_storage_dtype="fp8e4m3", use_sinks=True),
        dict(head_size=64, kv_storage_dtype="fp8e4m3", use_additive_bias=True),
        dict(head_size=64, block_n=32, block_m=512, kv_storage_dtype="fp8e4m3"),
        dict(nonpersist_decode="qb_minor"),
        dict(nonpersist_decode="bt_hkv_minor"),
        dict(nonpersist_decode="hq_minor_swz"),
        dict(block_m=64, block_n=64, head_size=64),
        # Constructor/support pass; the decode's gqa*Hq bound reaches 2**30.
        *[
            dict(
                persistent=True,
                persist_decode="bt_hkv_minor",
                seqlen_q=256,
                num_query_heads=h,
                num_kv_heads=1,
                head_size=64,
                seqlen_kv=64,
            )
            for h in (32767, 32768)
        ],
    ]
    return cases


def _gfx942_generated_cases():
    """The seeded draws: every draw is admitted, recorded in the native spec
    vectors (minus refusal text), and also compared live in the binding test."""
    rng = random.Random(_GFX942_SEED)
    return [_gfx942_supported_draw(rng) for _ in range(_GFX942_COUNT)]


def _gfx942_cases():
    seen = set()
    out = []
    for c in (
        *_gfx942_manual_cases(),
        *_gfx942_generated_cases(),
        *_GFX942_VECTOR_CASES,
    ):
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _gfx942_supported_draw(rng: random.Random) -> dict:
    """One draw from the gfx942 knob space that honours the gfx942 constraints
    the manual cases above reject one at a time: whole tiles, the mask pairings,
    the D128-only conflict-free V store and its swizzle, bf16-only narrow
    stores, the iglp / fence-mask exclusion, the grid-only kv_segments modes,
    the pipelined (two-buffer / V-prefetch) bf16 D128 persistent corner, the
    bias and paged carve-outs, the hq_minor_swz query-block parity and the LDS
    capacity. The refusals stay in the manual cases; a draw is meant to reach the
    kernel-facing answers (knobs, LDS, grid), so
    test_gfx942_seeded_draws_are_all_admitted requires every draw admitted."""
    head_size = rng.choice((64, 128))
    dtype = rng.choice(("bf16", "fp16"))
    seqlen_q = rng.choice((256, 512, 1024, 2048))
    seqlen_kv = rng.choice((256, 512, 1024, 2048))
    paged = rng.random() < 0.2
    # Pipelined: lds_num_buffers=2 / v_reg_prefetch need persistent bf16 D128
    # top-left causal CFVST at block_n=64, no window or sinks, no bias.
    pipelined = not paged and rng.random() < 0.2
    if pipelined:
        head_size, dtype = 128, "bf16"
    # kv_segments > 1 runs on the default grid only, without window, sinks, LSE,
    # bias or paged KV.
    split = not paged and not pipelined and rng.random() < 0.2
    bias = not paged and not split and not pipelined and rng.random() < 0.3
    causal = True if (pipelined or paged) else rng.choice((False, True, True))
    bottom_right = False
    window = 0
    if causal and not pipelined and not paged:
        bottom_right = seqlen_q <= seqlen_kv and rng.random() < 0.3
    if causal and not pipelined and not bottom_right and not split:
        window = rng.choice((0, 0, 128, 256))
    block_m = rng.choice((64, 128, 256))
    cfvst_ok = head_size == 128 and not paged
    if pipelined:
        use_cfvst = rng.choice((None, True))
    else:
        use_cfvst = rng.choice((None, False, True) if cfvst_ok else (None, False))
    # The XOR swizzle needs the CFVST path and a pow2 V^T row >= 64: block_n=64
    # with the default V pad.
    swizzle = (
        cfvst_ok and use_cfvst is not False and not pipelined and rng.random() < 0.3
    )
    # block_n divides the 64-row tile at block_m=64, and the LDS holds K+V at D128
    # only up to block_n=64.
    if pipelined or swizzle:
        block_n = 64
    elif head_size == 128 or block_m == 64:
        block_n = rng.choice((32, 64))
    else:
        block_n = rng.choice((32, 64, 128))
    persistent = pipelined or (not split and not paged and rng.random() < 0.5)
    iglp = rng.random() < 0.25
    decodes = ["qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz"]
    nonpersist = ["qb_minor", "bt_hkv_minor", "hq_minor_swz"]
    if causal and window == 0 and (seqlen_q // block_m) % 2:
        decodes.remove("hq_minor_swz")
        nonpersist.remove("hq_minor_swz")
    values = dict(
        batch=1 if paged else rng.choice((1, 2, 16, 128)),
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        num_query_heads=rng.choice((8, 16, 32)),
        num_kv_heads=rng.choice((2, 4, 8)),
        head_size=head_size,
        dtype=dtype,
        causal=causal,
        causal_bottom_right=bottom_right,
        sliding_window=window,
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=rng.choice((2, 4)),
        lds_k_group_pad=rng.choice((0, 8)),
        lds_row_pad=rng.choice((0, 4, 8, 16)),
        v_row_pad=None if swizzle else rng.choice((None, 0, 8, 32)),
        use_cfvst=use_cfvst,
        use_v_swizzle=rng.choice((None, True)) if swizzle else False,
        use_exp2_fast=rng.choice((None, False, True)),
        persistent=persistent,
        num_persistent=rng.choice((152, 304)),
        persist_decode=rng.choice(["auto"] + decodes),
        nonpersist_decode="auto" if split else rng.choice(["auto"] + nonpersist),
        interleave=rng.choice((False, True)),
        use_sinks=(
            False if (pipelined or split or paged) else rng.choice((False, False, True))
        ),
        emit_lse=False if split else rng.choice((False, True)),
        kv_segments=rng.choice((2, 4)) if split else 1,
        iglp=iglp,
        iglp_mode=rng.choice((0, 1)) if iglp else 0,
        pv_loop_order=rng.choice(("d_major", "k_major")),
        o_store_width=rng.choice((1, 2, 4)) if dtype == "bf16" else 4,
        pv_priority=rng.choice((0, 1, 2, 3)),
        pv_sched_fence_mask=None if iglp else rng.choice((None, 0, 0x10, 0x7FF)),
        causal_diag_split=causal
        and window == 0
        and not bottom_right
        and rng.random() < 0.3,
        window_wave_skip=window > 0 and rng.random() < 0.5,
        use_additive_bias=bias,
        use_bias_x4=rng.choice((None, False, True)) if bias else None,
    )
    # A pipelined draw has at least one of the two pipelining knobs on.
    values["lds_num_buffers"], values["v_reg_prefetch"] = (
        rng.choice(((2, False), (1, True), (2, True))) if pipelined else (1, False)
    )
    if paged:
        values["paged"] = True
        values["block_size"] = rng.choice((32,) if block_n == 32 else (32, 64))
        values["num_kv_blocks"] = (seqlen_kv // values["block_size"]) * rng.choice(
            (1, 2)
        )
    return values


def _gfx942_spec(overrides):
    spec = object.__new__(Gfx942AttentionDenseSpec)
    for f in fields(Gfx942AttentionDenseSpec):
        value = overrides.get(f.name, _BASE.get(f.name, f.default))
        object.__setattr__(spec, f.name, value)
    return spec


def _gfx942_verdicts(spec, arch="gfx942"):
    """(valid, reason, supports, supports_reason): Python's answers for ``spec``."""
    from kernels.gfx942 import attention_dense as gfx

    try:
        spec.__post_init__()
        valid, reason = True, ""
    except ValueError as e:
        valid, reason = False, str(e)
    ok, why = gfx.supports_attention_dense(spec, arch=arch)
    return valid, reason, bool(ok), why or ""


def gfx942_python_view(spec, arch="gfx942"):
    """Python's answers in the shape of the native binding's
    ``gfx942_attention_dense_describe``: verdicts and reasons, then, for a
    supported spec, resolved knobs, geometry/LDS, the runtime field lists and
    the actual runtime kernarg values (shape, fast-division, strides)."""
    from kernels.gfx942 import attention_dense as gfx

    valid, reason, ok, why = _gfx942_verdicts(spec, arch)
    view = dict(valid=valid, reason=reason, supports=ok, supports_reason=why)
    if not ok:
        return view
    view.update(
        resolved_use_cfvst=spec.resolved_use_cfvst(),
        resolved_v_row_pad=spec.resolved_v_row_pad(),
        resolved_use_v_swizzle=spec.resolved_use_v_swizzle(),
        resolved_use_exp2_fast=spec.resolved_use_exp2_fast(),
        resolved_use_bias_x4=spec.resolved_use_bias_x4(),
        resolved_waves_per_eu=spec.resolved_waves_per_eu(),
        resolved_persist_decode=spec.resolved_persist_decode,
        resolved_nonpersist_decode=spec.resolved_nonpersist_decode,
        runtime_shape=spec.runtime_shape,
        reads_strides=gfx.body_serves_strides(spec),
        bf16_cfvst_supported=gfx.bf16_cfvst_supported(spec),
        lds_row_stride=gfx._lds_row_stride(spec),
        k_group_pad_active=gfx._k_group_pad_active(spec),
        k_group_stride=gfx._k_group_stride(spec),
        lds_bytes=gfx._lds_bytes(spec),
        grid=list(gfx.attention_dense_grid(spec)),
        block=list(gfx.attention_dense_block(spec)),
        runtime_param_fields=list(spec.runtime_param_fields),
        runtime_kernarg_fields=list(spec.runtime_kernarg_fields),
    )
    try:
        args = gfx.attention_dense_runtime_args(spec)
    except ValueError as e:
        view.update(runtime_args_ok=False, runtime_args_reason=str(e), runtime_args=[])
    else:
        view.update(
            runtime_args_ok=True,
            runtime_args_reason="",
            runtime_args=[[k, int(v)] for k, v in args.items()],
        )
    return view


def split_gfx942_case(raw):
    """(spec overrides, arch) of one manual/generated case."""
    overrides = dict(raw)
    arch = overrides.pop("arch", "gfx942")
    return overrides, arch


# Hand-written boundary subset merged on top of _gfx942_manual_cases() +
# _gfx942_generated_cases() when building the native spec vectors.
_GFX942_VECTOR_CASES: tuple[dict, ...] = (
    {},
    dict(arch="gfx950"),
    dict(dtype="fp8e4m3"),
    dict(head_size=256),
    dict(block_m=0),
    dict(block_m=48),
    dict(block_m=544),
    dict(seqlen_q=384, block_m=256),
    dict(varlen=True),
    dict(ragged=True, seqlen_q=500),
    dict(ragged=True),
    dict(causal_bottom_right=True, sliding_window=128),
    dict(paged=True, block_size=16, num_kv_blocks=64, sliding_window=128),
    dict(paged=True, block_size=16, num_kv_blocks=64, block_m=16),
    dict(use_additive_bias=True, kv_segments=2),
    dict(use_additive_bias=True),
    dict(persistent=True, num_persistent=304),
    dict(persistent=True, persist_decode="hkv_major", num_persistent=304),
    dict(persistent=True, persist_decode="gqa_pair"),
    dict(nonpersist_decode="qb_minor"),
    dict(lds_num_buffers=2, persistent=True),
    dict(v_reg_prefetch=True),
    *[dict(kv_segments=s) for s in (0, 1, 3, 64, 65)],
    dict(kv_segments=3, persistent=True),
    dict(lds_row_pad=-4),
    dict(lds_row_pad=2),
    dict(iglp_mode=2),
    dict(o_store_width=8),
    dict(pv_sched_fence_mask=0x800),
    dict(pv_loop_order="k_major"),
    dict(block_n=256, head_size=128),
    dict(block_m=256, block_n=32, head_size=64),
    # The decode's gqa*Hq bound reaches 2**30 between these two.
    *[
        dict(
            persistent=True,
            persist_decode="bt_hkv_minor",
            seqlen_q=256,
            num_query_heads=h,
            num_kv_heads=1,
            head_size=64,
            seqlen_kv=64,
        )
        for h in (32767, 32768)
    ],
)


_GFX942_VECTOR_KEYS = (
    "resolved_use_cfvst",
    "resolved_v_row_pad",
    "resolved_use_v_swizzle",
    "resolved_use_exp2_fast",
    "resolved_use_bias_x4",
    "resolved_waves_per_eu",
    "resolved_persist_decode",
    "resolved_nonpersist_decode",
    "runtime_shape",
    "reads_strides",
    "bf16_cfvst_supported",
    "lds_row_stride",
    "k_group_pad_active",
    "k_group_stride",
    "lds_bytes",
    "grid",
    "block",
    "runtime_args_ok",
)


def _gfx942_expect(spec, arch="gfx942"):
    """The recorded answers: verdicts, resolved knobs, LDS/strides, decode
    choices and launch geometry from ``gfx942_python_view`` (minus ``*_reason``
    text and the verbose kernarg lists, which the binding test compares live)."""
    view = gfx942_python_view(spec, arch)
    result = dict(valid=view["valid"], supports=view["supports"])
    if view["supports"]:
        for key in _GFX942_VECTOR_KEYS:
            result[key] = view[key]
    return result


def _gfx942_build():
    from kernels.gfx942 import attention_dense as gfx

    cases = []
    for raw in _gfx942_cases():
        overrides, arch = split_gfx942_case(raw)
        expect = _gfx942_expect(_gfx942_spec(overrides), arch)
        cases.append(dict(spec=overrides, arch=arch, expect=expect))
    return {
        "_comment": "Generated with --regenerate; concrete gfx942 declared-type C contract "
        "over manual + seeded + boundary cases. int32/bool/optional-string only, no Python "
        "numeric-kind coercion. Verdicts, resolved knobs, LDS/strides, decode choices, "
        "launch geometry and tuning tables; refusal wording and full kernarg lists are "
        "compared live against the native binding.",
        "fields": [f.name for f in fields(Gfx942AttentionDenseSpec)],
        "defaults": {
            f.name: f.default
            for f in fields(Gfx942AttentionDenseSpec)
            if f.default is not MISSING
        },
        "tuned_waves_per_eu": {
            f"{d}_{dt}": gfx._tuned_waves_per_eu(d, dt)
            for d in (64, 128)
            for dt in ("bf16", "fp16")
        },
        "v_swizzle_width": {
            str(bn): gfx._v_swizzle_width(bn)
            for bn in (1, 16, 32, 48, 64, 96, 128, 256)
        },
        "generated": {"seed": _GFX942_SEED, "count": _GFX942_COUNT},
        "base": _BASE,
        "cases": cases,
    }


def test_gfx942_contract_matches_current_python():
    recorded = json.loads(GFX942_VECTORS.read_text(encoding="utf-8"))
    current = stamp_fingerprint(_gfx942_build())
    assert recorded == current, (
        f"gfx942 native contract drift: review, then run `{rerecord_command(GOLDEN_NAME)}` "
        "from the rocke directory and rerun rocke_attention_dense_gfx942_spec"
    )


def test_gfx942_vector_cases_cover_verdicts_and_geometry():
    """The recorded edge cases hold every verdict class the native check needs."""
    cases = _gfx942_build()["cases"]
    supported = [c for c in cases if c["expect"]["supports"]]
    assert any(not c["expect"]["valid"] for c in cases)
    assert any(c["expect"]["valid"] and not c["expect"]["supports"] for c in cases)
    assert {c["spec"].get("kv_segments", 1) for c in supported} >= {1, 3, 64}
    assert any(c["spec"].get("persistent") for c in supported)
    assert any(not c["expect"]["runtime_args_ok"] for c in supported)
    assert any(c["arch"] != "gfx942" for c in cases)


def test_gfx942_seeded_draws_are_all_admitted():
    """Every seeded draw is constructed and admitted by Python, and its runtime
    kernargs compute: the draws are constraint-aware, and the refusals live in the
    manual cases. Their scalar/knob/LDS/geometry answers are recorded in the native
    spec vectors and also compared live against the native binding."""
    specs = _gfx942_generated_cases()
    assert len(specs) == _GFX942_COUNT
    views = []
    for i, overrides in enumerate(specs):
        view = gfx942_python_view(_gfx942_spec(overrides))
        assert view["valid"] and view["supports"], (
            i,
            overrides,
            view["reason"] or view["supports_reason"],
        )
        assert view["runtime_args_ok"], (i, overrides, view["runtime_args_reason"])
        views.append(view)
    assert {s["dtype"] for s in specs} == {"bf16", "fp16"}
    assert {s["head_size"] for s in specs} == {64, 128}
    assert {s["block_m"] for s in specs} == {64, 128, 256}
    assert {s["kv_segments"] for s in specs} >= {1, 2, 4}
    assert any(s.get("paged") and s["sliding_window"] for s in specs)
    assert any(s.get("paged") for s in specs) and any(not s.get("paged") for s in specs)
    assert any(s["use_sinks"] and s["emit_lse"] for s in specs)
    assert any(s["lds_num_buffers"] == 2 for s in specs)
    assert any(s["v_reg_prefetch"] for s in specs)
    assert any(s["persistent"] for s in specs) and any(
        not s["persistent"] for s in specs
    )
    assert any(s["causal_bottom_right"] for s in specs)
    assert any(s["window_wave_skip"] for s in specs)
    assert any(s["causal_diag_split"] for s in specs)
    assert any(s["use_additive_bias"] for s in specs)
    assert any(v["resolved_use_v_swizzle"] for v in views)
    assert any(not v["resolved_use_cfvst"] for v in views)
    assert len({tuple(v["grid"]) for v in views}) > 10
    assert {v["resolved_persist_decode"] for v in views} >= {
        "qb_major",
        "hkv_major",
        "bt_hkv_minor",
        "hq_minor_swz",
    }


def test_gfx942_manual_cases_reach_every_host_verdict():
    """The manual (non-seeded) space spans refused-at-construction and
    valid-but-refused specs, bias paths and runtime-arg refusals."""
    views = [
        gfx942_python_view(_gfx942_spec(overrides), arch)
        for overrides, arch in map(split_gfx942_case, _gfx942_manual_cases())
    ]
    supported = [v for v in views if v["supports"]]
    assert any(not v["valid"] for v in views)
    assert any(v["valid"] and not v["supports"] for v in views)
    assert any(v["resolved_use_bias_x4"] for v in supported)
    assert any(not v["resolved_use_bias_x4"] for v in supported)
    assert any(not v["runtime_args_ok"] for v in supported)
    assert all(v["lds_bytes"] <= 65536 for v in supported)


if __name__ == "__main__":
    if sys.argv[1:] == ["--regenerate"]:
        VECTORS.write_text(_dump(stamp_fingerprint(_build())), encoding="utf-8")
        print(f"wrote {VECTORS}")
        gfx950_data = _gfx950_build()
        GFX950_VECTORS.write_text(
            _dump(stamp_fingerprint(gfx950_data)), encoding="utf-8"
        )
        supported = [c for c in gfx950_data["cases"] if c["expect"]["supports"]]
        print(
            f"wrote {GFX950_VECTORS}: {len(gfx950_data['cases'])} cases, "
            f"{len(supported)} supported, "
            f"{sum(c['expect']['runtime_args'] is None for c in supported)} runtime-args rejects"
        )
        gfx942_data = _gfx942_build()
        GFX942_VECTORS.write_text(
            _dump(stamp_fingerprint(gfx942_data)), encoding="utf-8"
        )
        supported942 = [c for c in gfx942_data["cases"] if c["expect"]["supports"]]
        print(
            f"wrote {GFX942_VECTORS}: {len(gfx942_data['cases'])} cases, "
            f"{len(supported942)} supported, "
            f"{sum(not c['expect']['runtime_args_ok'] for c in supported942)} runtime-args rejects"
        )
    else:
        sys.exit("usage: test_attention_dense_spec_vectors.py --regenerate")
