# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests for the gfx942 dense prefill kernel.

Covers the SPEC / VALIDATION / PUBLIC-SURFACE layer and the IR build. No GPU and
no comgr: ``build_attention_dense`` is exercised for its ``KernelDef``, not
compiled or launched. The GPU numeric lane lives in the live benchmark
(``benchmarks/gfx942/attention/prefill/benchmark_dense_prefill_live.py``) --
mirroring the gfx950 precedent, where numeric correctness is a bench gate rather
than a CI pytest.

The central invariant asserted here is the **supports/build contract**:
``supports_attention_dense(spec)[0] is True`` must imply
``build_attention_dense(spec)`` succeeds. A predicate more permissive than the
builder lets dispatch select a spec it cannot build.

NOT WIRED INTO CI: like ``test_attention_dense_golden.py``, this file lives under
``library/tests/``, which ``platform/tests/run_all.py`` does NOT collect (it only
pytests ``platform/tests/``). Run it manually:

    cd rocke/library
    PYTHONPATH=../platform/python:. python -m pytest \
        tests/test_attention_dense_gfx942.py

The gfx942 golden-IR lane is a SEPARATE file, ``test_attention_dense_gfx942_golden.py``
with its own fixture (``tests/golden/attention_dense_gfx942_ir_sha256.json``). The
gfx950 ``test_attention_dense_golden.py`` and its fixture stay gfx942-free, which is
what keeps the gfx950 goldens untouched by anything in this file.
"""

import dataclasses
import functools
import hashlib
import inspect
import re

import pytest

from kernels.common._attention_dense_strides import (
    DENSE_STRIDE_NAMES,
    packed_launch_strides,
)
from kernels.common.attention_dense_decode import FASTDIV_DIVIDEND_LIMIT
from kernels.common.attention_dense_spec import attention_dense_cache_key
from kernels.gfx942.attention_dense import (
    _BLOCK_M,
    _DEFAULT_LDS_ROW_PAD,
    AttentionDenseSpec,
    Gfx942AttentionDenseSpec,
    _as_gfx942_spec,
    _k_group_pad_active,
    _k_group_stride,
    _lds_bytes,
    _tuned_waves_per_eu,
    _use_kdb,
    _use_vpf,
    _v_row_pad,
    _v_swizzle_width,
    attention_dense_block,
    attention_dense_grid,
    attention_dense_runtime_args,
    attention_dense_signature,
    bf16_cfvst_supported,
    body_serves_strides,
    build_attention_dense,
    default_use_exp2_fast,
    gfx942_kernel_name,
    run_attention_dense_torch,
    supports_attention_dense,
)
from rocke.tests.bool_flags import bool_flag_refusal

# Query rows per CTA baked into the P0 body; block_n must divide it. IMPORTED, not
# restated: a local literal here would silently stop testing the shipped geometry the
# moment the kernel's tile changed.
_EXPECTED_WORKGROUP_SIZE = (_BLOCK_M // 32) * 64  # 8 wave64s = 512 threads

# The gfx942-private knobs: the fields Gfx942AttentionDenseSpec adds on top of the
# shared spec. Discovered by reflection rather than restated, so it cannot go stale
# when a knob is added or removed.
_PRIVATE_FIELDS = set(Gfx942AttentionDenseSpec.__dataclass_fields__) - set(
    AttentionDenseSpec.__dataclass_fields__
)


def _spec(**kw) -> Gfx942AttentionDenseSpec:
    base = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_n=64,
    )
    base.update(kw)
    return Gfx942AttentionDenseSpec(**base)


def test_bottom_right_field_is_keyword_only_without_shifting_concrete_signatures():
    """Adding a shared semantic flag must not move existing positional callers."""
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

    shared_positionals = (
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
        "head_size",
        "causal",
        "dtype",
        "sliding_window",
        "ragged",
        "varlen",
        "block_m",
        "block_n",
        "waves_per_eu",
        "lds_k_group_pad",
        "persistent",
        "num_persistent",
        "interleave",
        "persist_decode",
        "lazy_rescale",
        "paged",
        "block_size",
        "num_kv_blocks",
        "use_sinks",
    )
    concrete_suffixes = {
        Gfx942AttentionDenseSpec: (
            "lds_row_pad",
            "v_row_pad",
            "use_cfvst",
            "use_v_swizzle",
            "use_exp2_fast",
            "iglp",
        ),
        Gfx950AttentionDenseSpec: ("lds_v_row_pad", "wide_lds_dma"),
    }

    for spec_type, suffix in concrete_suffixes.items():
        params = inspect.signature(spec_type).parameters
        assert (
            params["causal_bottom_right"].kind is inspect.Parameter.KEYWORD_ONLY
        ), spec_type.__name__
        assert params["causal_bottom_right"].default is False
        for kw_only in ("nonpersist_decode", "chiplet_num_xcds"):
            assert (
                params[kw_only].kind is inspect.Parameter.KEYWORD_ONLY
            ), spec_type.__name__
        positionals = tuple(
            name
            for name, param in params.items()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )
        assert positionals == shared_positionals + suffix, spec_type.__name__


def _lower(kd, arch: str = "gfx942") -> str:
    """Lower a built ``KernelDef`` to LLVM IR text. CPU-only -- no comgr, no GPU."""
    from rocke.core.lower_llvm import (
        _lower_kernel_to_llvm_python,
        _resolve_llvm_flavor,
    )

    return _lower_kernel_to_llvm_python(
        kd, arch=arch, llvm_flavor=_resolve_llvm_flavor()
    )


# Memoized: the injectivity cases rebuild each base spec once per field.
@functools.cache
def _ir_body_sha(spec, *, arch: str = "gfx942", build=build_attention_dense) -> str:
    """SHA of the lowered IR with the kernel SYMBOL normalised out.

    The symbol appears in the ``define``, in the ``@smem_pool.<name>`` global and in
    every reference to either, so WITHOUT this normalisation any name change would
    make the IR text trivially differ and the injectivity property below would be
    vacuous -- it would only ever be observing the name change it is trying to
    justify. Same idiom as the out-of-tree ``ir_body_probe`` that proved the P0->gfx942
    identifier rename codegen-neutral.

    ``arch`` / ``build`` exist only for the gfx950 positive control
    (:func:`test_ir_body_probe_detects_a_baked_shape_on_the_gfx950_control`); every
    gfx942 assertion uses the defaults.
    """
    kd = build(spec, arch=arch)
    body = _lower(kd, arch).replace(kd.name, "KERNEL")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# in-scope cohort: supports accepts, build emits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 128])
def test_supports_accepts_in_scope_cohort(dtype, d):
    ok, why = supports_attention_dense(_spec(dtype=dtype, head_size=d), arch="gfx942")
    assert ok, why


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "hq,hkv", [(128, 8), (32, 32), (16, 4), (40, 8), (28, 4)]  # MHA, GQA, non-pow2
)
def test_build_emits_kernel_for_in_scope_cohort(dtype, d, causal, hq, hkv):
    """The P0 body builds for every shape the port claims, and names itself
    consistently with the batch-unique name dispatch/the launcher cache key on."""
    spec = _spec(
        dtype=dtype, head_size=d, causal=causal, num_query_heads=hq, num_kv_heads=hkv
    )
    kd = build_attention_dense(spec, arch="gfx942")
    assert kd.name == gfx942_kernel_name(spec)
    assert kd.attrs["max_workgroup_size"] == _EXPECTED_WORKGROUP_SIZE


def test_build_rejects_non_gfx942():
    with pytest.raises(NotImplementedError, match="gfx942-only"):
        build_attention_dense(_spec(), arch="gfx950")


# --------------------------------------------------------------------------- #
# kernel-name identity: batch is baked into the buffer extents but omitted from
# the shared kernel_name(), so a name-keyed cache would serve the B=1 binary for
# a B>1 launch and read out of bounds. gfx942_kernel_name() is the guard.
# --------------------------------------------------------------------------- #
def test_kernel_name_pins_the_two_shipped_cache_collisions():
    """Regression pin for the two collisions this kernel has ACTUALLY shipped.

    batch and waves_per_eu are both baked into the artifact but omitted from the
    shared ``kernel_name()``: batch sizes the buffer-resource extents, waves_per_eu is
    emitted as ``amdgpu-waves-per-eu`` and changes register allocation. Either one
    colliding in a name-keyed cache serves the wrong binary.

    This is the narrow historical pin. The GENERAL property -- no field of either
    dataclass may move the IR without moving the name -- is
    :func:`test_kernel_name_covers_every_baked_parameter` below, which discovers the
    fields by reflection and therefore cannot go stale when one is added.
    """
    assert gfx942_kernel_name(_spec(waves_per_eu=2)) != gfx942_kernel_name(
        _spec(waves_per_eu=3)
    )
    a = build_attention_dense(_spec(waves_per_eu=2), arch="gfx942")
    c = build_attention_dense(_spec(waves_per_eu=3), arch="gfx942")
    assert a.attrs["waves_per_eu"] != c.attrs["waves_per_eu"]
    assert a.name != c.name


# --------------------------------------------------------------------------- #
# kernel-name injectivity, PROPERTY-BASED over both dataclasses
#
# The bug class: `_DENSE_LAUNCHER_CACHE` is keyed on the kernel name and its
# `assert art.kernel_name == key` PASSES on a collision, so two IR-distinct configs
# that share a name silently serve the FIRST-compiled binary. This kernel has
# shipped that bug twice (batch, then waves_per_eu) because the guard test
# hand-enumerated the fields it checked -- so every field added afterwards was
# uncovered by construction. The tables below are driven by reflection over
# ``__dataclass_fields__`` and a completeness test makes a new field FAIL until it
# is given a perturbation, which is the whole point.
# --------------------------------------------------------------------------- #

# Fields the builder rejects outright in every legal combination: there is no second
# legal value to perturb to, so the property is untestable (and uninteresting -- an
# unbuildable config cannot collide with anything). Rejection itself is covered by
# test_supports_rejects_modes_deferred_to_later_phases.
_UNBUILDABLE_SPEC_FIELDS = frozenset(
    {
        "varlen",
    }
)

# Fields that move the NAME but never the gfx942 IR. Over-naming is SAFE -- it costs
# a duplicate compile and can never serve a wrong binary -- so these are recorded,
# not asserted against. lazy_rescale is a gfx950-only lever (this builder never reads
# spec.lazy_rescale) that the SHARED kernel_name() nevertheless tags with `lazyrs`.
_NAME_ONLY_SPEC_FIELDS = frozenset({"lazy_rescale"})

# Second LEGAL values per field. Every candidate is filtered through
# supports_attention_dense before use, so a candidate that is illegal for a given
# base is skipped rather than asserted on; listing several per field keeps coverage
# when one base rejects one of them (e.g. the KDB/VPF depth needs BF16 D128 CFVST).
_SPEC_PERTURBATIONS = {
    # The shape fields (batch, both seqlens, both head counts) are _RUNTIME_PARAM_FIELDS
    # on BOTH grids: every perturbation must move only the kernarg values, never the
    # body, name or cache key (see test_kernel_name_covers_every_baked_parameter).
    # Two values each so every base, the persistent one included, sees a live change:
    # 4096 is a no-op against the persistent base (which pins 4096) -- hence 2048.
    "batch": (2, 4),
    "seqlen_q": (4096, 2048),
    "seqlen_kv": (4096, 2048),
    "num_query_heads": (32, 8),
    "num_kv_heads": (8, 2),
    "head_size": (64, 128),
    "causal": (False, True),
    "causal_bottom_right": (True,),
    "dtype": ("bf16", "fp16"),
    "sliding_window": (64, 128),  # multiples of block_n=64; base is causal
    "ragged": (True, False),  # aligned base + ragged: bounded Q load, guarded store
    "varlen": (),  # unbuildable
    "paged": (False, True),  # legal only at the paged base
    "block_size": (32, 64),  # paged-only
    "num_kv_blocks": (128, 512),  # paged-only
    "block_m": (128, 512),
    "block_n": (32, 128),
    "waves_per_eu": (3, 4),
    "lds_k_group_pad": (0, 16),
    "persistent": (True, False),
    "num_persistent": (152, 304),
    "interleave": (True, False),
    "persist_decode": ("qb_major", "hkv_major", "bt_hkv_minor"),
    "nonpersist_decode": ("bt_hkv_minor", "qb_minor", "hq_minor_swz"),
    "chiplet_num_xcds": (1, 4),
    "lazy_rescale": (False, True),
    "use_sinks": (True,),
}

# The gfx942-private half of the same table: fields Gfx942AttentionDenseSpec adds on
# top of the shared spec. Split from _SPEC_PERTURBATIONS only so the completeness
# check below can name which half a missing field belongs to; both halves are applied
# to the SAME object, since there is one spec and one builder signature.
_PRIVATE_PERTURBATIONS = {
    "lds_row_pad": (0, 16),
    "v_row_pad": (0, 64),
    "use_cfvst": (False, True),
    "use_v_swizzle": (False, True),
    "use_exp2_fast": (False, True),
    "iglp": (True, False),
    "lds_num_buffers": (2,),  # BF16 D128 CFVST enables KDB
    "v_reg_prefetch": (True,),  # independent V register prefetch
    "iglp_mode": (1,),  # legal only with iglp=True -> the *_iglp base
    "pv_loop_order": ("k_major",),
    "o_store_width": (1, 2),
    "pv_priority": (1, 3),
    "pv_sched_fence_mask": (0, 0x108),
    "causal_diag_split": (True,),
    "window_wave_skip": (True,),  # legal only with a causal window -> the *_swa base
    "emit_lse": (True, False),
    "kv_segments": (2, 4),  # default grid only; skipped on the persistent base
    # Lookahead keys past the diagonal (causal bases only; the dataclass rejects it
    # with causal=False).
    "right_bound": (64, 128),
    "use_additive_bias": (True,),
    # Legal only with use_additive_bias=True -> the *_bias bases. A value equal to the
    # policy's verdict is the same body and name, so on the bases where the policy picks
    # the 4-wide loads only False moves the IR (and the name), and on the scalar-policy
    # base only True does.
    "use_bias_x4": (True, False),
    "qk_lookahead": (False, True),  # on only in the *_qkla base's scope
    # fp8 KV: legal only on the naive-V (non-cfvst) bases -- _fp8_kv_refusal
    # rejects the transposed V^T path, paged/varlen, persistent and sinks.
    "kv_storage_dtype": ("fp8e4m3",),
}

_PERTURBATIONS = {**_SPEC_PERTURBATIONS, **_PRIVATE_PERTURBATIONS}

# Base configurations the perturbations are applied to, one field at a time. Chosen
# so every structurally distinct arm of the builder is a base: CFVST on
# (FP16 D128 and opt-in BF16 D128), naive V on BF16 D128, and both
# D64 dtypes (packed 2-rows-per-DMA + the
# K row-group pad + the wpe=4 tune), and the P4 persistent grid -- without which
# num_persistent / interleave / persist_decode are inert and their coverage vacuous,
# and the runtime-shape claim would be checked on the default grid only.
# The iglp base is what makes iglp_mode (read only under iglp=True) reachable.
# The *_kdbvpf bases enable BOTH independent pipeline levers explicitly; changing
# lds_num_buffers no longer implicitly enables V prefetch. Every other knob is
# also perturbed inside the combined pipeline body,
# including iglp_mode (iglp base) and the persistent-grid fields (persistent base).
# The paged base is the one baked-shape arm, and the only one paged/block_size/
# num_kv_blocks can be perturbed at.
_INJECTIVITY_BASES = {
    "d128_fp16_cfvst": dict(head_size=128, dtype="fp16"),
    "d128_fp16_cfvst_iglp": dict(head_size=128, dtype="fp16", iglp=True),
    "d128_bf16_naive": dict(head_size=128, dtype="bf16"),
    "d128_bf16_cfvst": dict(head_size=128, dtype="bf16", use_cfvst=True),
    "persistent_d128_bf16_cfvst": dict(
        head_size=128,
        dtype="bf16",
        use_cfvst=True,
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
    ),
    "d128_bf16_kdbvpf": dict(
        head_size=128,
        dtype="bf16",
        use_cfvst=True,
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
        lds_num_buffers=2,
        v_reg_prefetch=True,
    ),
    "d128_bf16_kdbvpf_iglp": dict(
        head_size=128,
        dtype="bf16",
        use_cfvst=True,
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
        lds_num_buffers=2,
        v_reg_prefetch=True,
        iglp=True,
    ),
    "d64_fp16": dict(head_size=64, dtype="fp16"),
    "d64_bf16": dict(head_size=64, dtype="bf16"),
    # The sliding-window base is what makes window_wave_skip reachable.
    "d128_fp16_swa": dict(head_size=128, dtype="fp16", sliding_window=128),
    "persistent_d128_fp16": dict(
        head_size=128,
        dtype="fp16",
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
    ),
    # The bias bases are what make use_bias_x4 reachable, and put every other knob
    # through the bias-on body (a refused combination is skipped, not asserted on).
    "d128_fp16_bias": dict(head_size=128, dtype="fp16", use_additive_bias=True),
    "d64_bf16_bias": dict(head_size=64, dtype="bf16", use_additive_bias=True),
    # fp16 D128, 256-row tile, no mask (the policy's former scalar group).
    "d128_fp16_full_bias": dict(
        head_size=128, dtype="fp16", causal=False, use_additive_bias=True
    ),
    "persistent_d128_bf16_bias": dict(
        head_size=128,
        dtype="bf16",
        use_additive_bias=True,
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
    ),
    "persistent_d128_bf16_kdbvpf": dict(
        head_size=128,
        dtype="bf16",
        use_cfvst=True,
        lds_num_buffers=2,
        v_reg_prefetch=True,
        persistent=True,
        num_persistent=228,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
    ),
    # qk_lookahead on, in its scope (persistent BF16 D128 KDB + VPF + diag split, K
    # row pad 0) on its xcd_local decode (num_persistent 304, Hq 32).
    "persistent_d128_bf16_qkla": dict(
        qk_lookahead=True,
        persist_decode="xcd_local",
        head_size=128,
        dtype="bf16",
        use_cfvst=True,
        lds_num_buffers=2,
        v_reg_prefetch=True,
        causal_diag_split=True,
        lds_row_pad=0,
        persistent=True,
        num_persistent=304,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
    ),
    "paged_d128_fp16": dict(
        head_size=128,
        dtype="fp16",
        sliding_window=256,
        paged=True,
        block_size=16,
        num_kv_blocks=256,
    ),
}


# The shape fields the gfx942 body reads only from kernel params. Reflected off the
# spec rather than restated, so the injectivity test follows the kernel's own ABI.
_RUNTIME_PARAM_FIELDS = frozenset(_spec().runtime_param_fields)


# Every persistent decode order the gfx942 body emits.
_PERSIST_DECODES = sorted(
    Gfx942AttentionDenseSpec.supported_persist_decodes() - {"auto"}
)


def _decode_kw(decode: str) -> dict:
    """Pin ``decode``; hq_minor_swz and xcd_local also need num_persistent divisible
    by the XCD count (the base's 228 is not)."""
    kw = dict(persist_decode=decode)
    if decode in ("hq_minor_swz", "xcd_local"):
        kw["num_persistent"] = 224
    return kw


def _persistent_spec(**kw) -> Gfx942AttentionDenseSpec:
    """The persistent injectivity base, with overrides.

    Persistent used to be the one gfx942 sub-mode that baked the shape and head
    counts; it now reads them from kernel params like the default grid, and only
    ``num_persistent`` and the RESOLVED decode order stay baked. Callers that sweep
    the shape pin ``persist_decode`` so ``"auto"`` cannot flip the order mid-sweep --
    the auto case has its own test
    (:func:`test_auto_persist_decode_keys_on_the_resolved_order`).
    """
    return _spec(**{**_INJECTIVITY_BASES["persistent_d128_fp16"], **kw})


def _injectivity_field_ids():
    """One case per field of the gfx942 spec, by reflection.

    Reflection at COLLECTION time is what makes this suite self-extending: a field
    added to the dataclass immediately becomes its own pytest case, and (having no
    perturbation entry) fails the completeness test below until it is given one.
    """
    return [
        pytest.param(f, id=f"private.{f}" if f in _PRIVATE_FIELDS else f"spec.{f}")
        for f in Gfx942AttentionDenseSpec.__dataclass_fields__
    ]


def test_perturbation_table_covers_every_dataclass_field():
    """Anti-staleness gate. Reflection finds the fields; this asserts the table knows
    them all, so ADDING a field to the spec fails here with a clear message instead of
    silently going uncovered -- which is exactly how ``batch`` and then
    ``waves_per_eu`` each shipped a launcher-cache collision."""
    declared = set(Gfx942AttentionDenseSpec.__dataclass_fields__)
    tabled = set(_PERTURBATIONS)
    assert declared == tabled, (
        "Gfx942AttentionDenseSpec: perturbation table is out of sync with the "
        f"dataclass (missing {sorted(declared - tabled)}, "
        f"stale {sorted(tabled - declared)})"
        " -- every field must be given a second LEGAL value (or an empty tuple "
        "plus an entry in _UNBUILDABLE_SPEC_FIELDS) so the name-injectivity "
        "property below actually covers it"
    )
    # The split into halves must also stay honest, so a knob promoted from private to
    # shared (or vice versa) does not sit unnoticed in the wrong table.
    assert set(_PRIVATE_PERTURBATIONS) == _PRIVATE_FIELDS, (
        "_PRIVATE_PERTURBATIONS does not match the fields Gfx942AttentionDenseSpec "
        f"adds on top of AttentionDenseSpec: {sorted(_PRIVATE_FIELDS)}"
    )


@pytest.mark.parametrize("field", _injectivity_field_ids())
def test_kernel_name_covers_every_baked_parameter(field):
    """IR body differs => kernel name differs, for EVERY field of the spec.

    One-directional on purpose. The dangerous direction is IR-differs / name-identical:
    ``_DENSE_LAUNCHER_CACHE`` is keyed on the name and would serve the first-compiled
    binary for the second config -- a silent wrong answer (or an out-of-bounds read,
    which is what the ``batch`` collision was). The other direction, name-differs /
    IR-identical, is merely a duplicate compile and is therefore ALLOWED: it is the
    normal state for ``lazy_rescale`` (a gfx950 lever this builder ignores, tagged by
    the shared ``kernel_name()``) and for ``lds_row_pad`` / ``v_row_pad`` at D64,
    where the tag is emitted on "differs from default" rather than on "is live in
    this build" -- deliberately, because over-tagging is free and under-tagging is
    the bug.

    ``lds_k_group_pad`` is likewise correctly inert at D128 (it pads per row there,
    via ``_lds_row_stride``), so it must move neither the name nor the IR at the D128
    bases and both at the D64 ones. The test tolerates that by asserting the property
    per (base, value) rather than requiring a difference everywhere.

    The IR is compared with the symbol normalised out (:func:`_ir_body_sha`) --
    otherwise the name change alone would make the IR differ and the implication
    would hold vacuously.

    The shape fields (:data:`_RUNTIME_PARAM_FIELDS`) are held to the STRONGER,
    two-way property on every base, persistent included: the perturbation moves the
    kernarg values (``attention_dense_runtime_args``) and nothing else -- body, name
    and cache key all stay put. The one sanctioned exception is a persistent
    ``persist_decode="auto"`` base whose resolved order flips with the shape; that
    must move the name and key together, which the one-way property already checks.
    That the IR probe CAN see a baked shape is proven by the gfx950 positive control
    (:func:`test_ir_body_probe_detects_a_baked_shape_on_the_gfx950_control`).
    """
    candidates = _PERTURBATIONS[field]
    runtime_field = field in _RUNTIME_PARAM_FIELDS
    tried = 0
    ir_moved = 0
    violations = []
    runtime_violations = []
    runtime_tried = 0
    runtime_tried_persistent = 0
    for base_id, base_kw in _INJECTIVITY_BASES.items():
        base_spec = _spec(**base_kw)
        ok, why = supports_attention_dense(base_spec, arch="gfx942")
        assert ok, f"base {base_id} must be in scope: {why}"
        expected_runtime = _RUNTIME_PARAM_FIELDS if not base_spec.paged else set()
        assert set(base_spec.runtime_param_fields) == expected_runtime, (
            f"base {base_id} declares runtime fields "
            f"{base_spec.runtime_param_fields}, expected {sorted(expected_runtime)}"
        )
        base_name = gfx942_kernel_name(base_spec)
        base_sha = _ir_body_sha(base_spec)
        base_key = attention_dense_cache_key(base_spec, arch="gfx942")
        base_args = attention_dense_runtime_args(base_spec)
        current = getattr(base_spec, field)
        for value in candidates:
            if value == current:
                continue
            try:
                alt_spec = dataclasses.replace(base_spec, **{field: value})
            except (ValueError, ZeroDivisionError):
                continue  # the dataclass validator rejected it: not a legal value
            ok, _ = supports_attention_dense(alt_spec, arch="gfx942")
            if not ok:
                continue  # out of scope for this base; another base may accept it
            tried += 1
            alt_name = gfx942_kernel_name(alt_spec)
            alt_sha = _ir_body_sha(alt_spec)
            if alt_sha != base_sha:
                ir_moved += 1
                if alt_name == base_name:
                    violations.append(f"{base_id}: {field}={value!r}")
            decode_flipped = alt_spec.persistent and (
                alt_spec.resolved_persist_decode != base_spec.resolved_persist_decode
            )
            if runtime_field and base_spec.runtime_shape and not decode_flipped:
                runtime_tried += 1
                runtime_tried_persistent += int(alt_spec.persistent)
                moved = [
                    what
                    for what, same in (
                        ("IR body", alt_sha == base_sha),
                        ("kernel name", alt_name == base_name),
                        (
                            "cache key",
                            attention_dense_cache_key(alt_spec, arch="gfx942")
                            == base_key,
                        ),
                        (
                            "NOT the kernarg values",
                            attention_dense_runtime_args(alt_spec) != base_args,
                        ),
                    )
                    if not same
                ]
                if moved:
                    runtime_violations.append(f"{base_id}: {field}={value!r} {moved}")
    assert not violations, (
        f"{field} changes the emitted IR but NOT the kernel name at "
        f"{violations} -- two distinct binaries would share one _DENSE_LAUNCHER_CACHE "
        f"key and the second launch would be served the first one's HSACO. Tag the "
        f"field in gfx942_kernel_name (shared fields: via the shared kernel_name or "
        f"its sibling logic; gfx942-private fields: in _tuning_name_tags)"
    )
    # Anti-vacuity, per field: the property above is trivially true for a field that
    # was never legally perturbed, so require that each field is either declared
    # unbuildable or actually exercised somewhere.
    if field in _UNBUILDABLE_SPEC_FIELDS:
        assert tried == 0, (
            f"{field} is listed in _UNBUILDABLE_SPEC_FIELDS but a perturbation "
            f"was accepted -- if it is now supported, give it real candidates and "
            f"drop it from that set"
        )
        return
    assert tried, (
        f"{field}: no candidate in {candidates!r} was accepted by "
        f"supports_attention_dense at ANY base, so the injectivity property was not "
        f"exercised for this field at all. Add a legal second value."
    )
    if runtime_field:
        assert not runtime_violations, (
            f"{field} is a runtime kernel param, but a perturbation moved "
            f"{runtime_violations} -- the body is baking it again (one binary no "
            f"longer serves every shape) or the kernarg no longer carries it"
        )
        # Anti-vacuity: the two-way property must have run, and on BOTH grids.
        assert runtime_tried and runtime_tried_persistent, (
            f"{field}: the runtime-param property was exercised {runtime_tried} "
            f"time(s), {runtime_tried_persistent} on the persistent base -- "
            f"strengthen the candidates"
        )
        return
    # ... and that it actually reaches codegen somewhere, unless it is a documented
    # name-only field. A field that never moves IR anywhere is either dead in this
    # builder (say so here) or the perturbations are too weak to reach it.
    if field in _NAME_ONLY_SPEC_FIELDS:
        assert ir_moved == 0, (
            f"{field} is documented in _NAME_ONLY_SPEC_FIELDS as never reaching "
            f"gfx942 codegen, but it moved the IR in {ir_moved} case(s) -- it is now "
            f"a live lever; remove it from that set"
        )
        return
    assert ir_moved, (
        f"{field}: {tried} legal perturbation(s) were built and NONE changed "
        f"the emitted IR. Either the field is dead in this builder (add it to "
        f"_NAME_ONLY_SPEC_FIELDS with a reason) or the candidates are too weak"
    )


@pytest.mark.parametrize("decode", _PERSIST_DECODES)
def test_persistent_grid_shares_one_kernel_across_batches(decode):
    """The persistent grid reads batch from a kernel param too: every batch is ONE
    name, ONE body and ONE cache key, with no ``_b{N}`` token.

    This was the collision that once shipped -- a body indexing with a baked batch
    while the name omitted it served the first config's HSACO for the second and read
    out of bounds. With batch a kernarg on both grids the safe state is the opposite
    one, and it must hold byte-for-byte or the body is baking batch again; the batch
    still has to reach the launch, so the kernarg values must differ per batch. That
    the IR probe can see a baked batch at all is the gfx950 control
    (:func:`test_ir_body_probe_detects_a_baked_shape_on_the_gfx950_control`).

    The decode is pinned: ``"auto"`` would flip order with batch, which is a
    separate identity (:func:`test_auto_persist_decode_keys_on_the_resolved_order`).
    """
    specs = [_persistent_spec(batch=b, **_decode_kw(decode)) for b in (1, 2, 4, 8)]
    assert all(s.runtime_shape for s in specs)
    names = {gfx942_kernel_name(s) for s in specs}
    assert len(names) == 1, f"persistent batches split the name: {names}"
    assert not re.search(r"_b\d+", names.pop())
    assert len({attention_dense_cache_key(s, arch="gfx942") for s in specs}) == 1
    assert len({_ir_body_sha(s) for s in specs}) == 1
    assert [attention_dense_runtime_args(s)["batch"] for s in specs] == [1, 2, 4, 8]


def test_kernel_name_drops_batch_on_the_runtime_shape_grid():
    """The other direction: one binary per shape means no batch token at all.

    A batch token here would be a silent duplicate compile per batch size -- safe,
    but it would mean the runtime-shape path is not actually delivering the single
    binary it claims. Byte-level, so it fails if the body starts baking batch again.
    """
    lo, hi = _spec(batch=1), _spec(batch=4)
    assert lo.runtime_shape
    assert gfx942_kernel_name(lo) == gfx942_kernel_name(hi)
    assert _ir_body_sha(lo) == _ir_body_sha(hi)


@pytest.mark.parametrize(
    "make", [_spec, _persistent_spec], ids=["default_grid", "persistent_grid"]
)
def test_build_emits_one_symbol_across_batches(make):
    """The BUILT symbol (not just ``gfx942_kernel_name``) is batch-free on both grids,
    so the name the launcher cache asserts against cannot split per batch."""
    lo = build_attention_dense(make(batch=1), arch="gfx942")
    hi = build_attention_dense(make(batch=4), arch="gfx942")
    assert lo.name == hi.name == gfx942_kernel_name(make(batch=4))


# (Hq, Hkv): GQA 16, non-pow2 GQA 5 and 7, MHA.
_HEAD_CONFIGS = ((128, 8), (40, 8), (28, 4), (32, 32))


@pytest.mark.parametrize("decode", _PERSIST_DECODES)
def test_persistent_grid_shares_one_kernel_across_head_configs(decode):
    """The persistent work decode divides by the runtime head counts (through the
    fast-division kernargs), so every head config -- pow2 and non-pow2 GQA, MHA --
    is ONE name, ONE body and ONE cache key per decode order, with no hq/kv token.

    The head counts still have to reach the launch: each config gets distinct
    kernarg values, fast-division pairs included. That the IR probe can see baked
    head counts is the gfx950 control
    (:func:`test_ir_body_probe_detects_a_baked_shape_on_the_gfx950_control`), so the
    single-body assertion here is not vacuous. hq_minor_swz and xcd_local need Hq
    divisible by the XCD count, so they skip the configs that are not."""
    configs = [
        (hq, hkv)
        for hq, hkv in _HEAD_CONFIGS
        if decode not in ("hq_minor_swz", "xcd_local") or hq % 8 == 0
    ]
    assert len(configs) >= 3
    specs = [
        _persistent_spec(
            **{**_decode_kw(decode), "num_query_heads": hq, "num_kv_heads": hkv}
        )
        for hq, hkv in configs
    ]
    for s in specs:
        ok, why = supports_attention_dense(s, arch="gfx942")
        assert ok, why
    names = {gfx942_kernel_name(s) for s in specs}
    assert len(names) == 1, f"persistent head configs split the name: {names}"
    assert not re.search(r"_(hq|kv)\d+", names.pop())
    assert len({attention_dense_cache_key(s, arch="gfx942") for s in specs}) == 1
    assert len({_ir_body_sha(s) for s in specs}) == 1
    # Every config has a distinct Hq (128, 40, 28, 32) and gqa (16, 5, 7, 1), and
    # each decode divides by one of them, so the fast-division pairs must differ
    # too; the exact values are pinned by the kernarg-ABI test below.
    args = [attention_dense_runtime_args(s) for s in specs]
    pairs = [
        tuple(v for k, v in a.items() if k.endswith(("_magic", "_shift"))) for a in args
    ]
    assert len(set(pairs)) == len(specs)


def test_kernel_name_drops_heads_on_the_runtime_shape_grid():
    """The other direction: the default grid reads both head counts from kernel
    params, so every head config is ONE name and ONE body, with no hq/kv token."""
    specs = [_spec(num_query_heads=hq, num_kv_heads=hkv) for hq, hkv in _HEAD_CONFIGS]
    assert all(s.runtime_shape for s in specs)
    names = {gfx942_kernel_name(s) for s in specs}
    assert len(names) == 1, f"runtime-shape head configs split the name: {names}"
    assert not re.search(r"_(hq|kv)\d+", names.pop())
    assert len({_ir_body_sha(s) for s in specs}) == 1


@pytest.mark.parametrize(
    "make",
    [
        _spec,
        lambda **kw: _persistent_spec(persist_decode="qb_major", **kw),
        lambda **kw: _persistent_spec(persist_decode="hkv_major", **kw),
    ],
    ids=["ordinary", "persistent_qb", "persistent_hkv"],
)
def test_lse_ir_uses_runtime_sequence_and_head_counts(make):
    """One LSE binary must serve different Sq/Hq values on every runtime path.

    The LSE layout is [B,Hq,Sq,1], so a baked Hq or Sq in its flat output index
    makes otherwise-shared binaries write the wrong row for another launch shape.
    """
    specs = [
        make(
            batch=batch,
            seqlen_q=sq,
            seqlen_kv=sq,
            num_query_heads=hq,
            num_kv_heads=hkv,
            emit_lse=True,
        )
        for batch, sq, hq, hkv in ((1, 512, 8, 2), (2, 1024, 16, 4))
    ]
    assert all(s.runtime_shape for s in specs)
    assert len({attention_dense_cache_key(s, arch="gfx942") for s in specs}) == 1
    assert len({_ir_body_sha(s) for s in specs}) == 1


def test_ir_body_probe_detects_a_baked_shape_on_the_gfx950_control():
    """Positive control for every "one body across shapes" assertion above.

    gfx942 no longer bakes the shape anywhere, so no gfx942 spec can show that
    :func:`_ir_body_sha` would SEE a baked batch / seqlen / head count -- a probe
    that normalised them away would make all those assertions pass vacuously. The
    gfx950 ragged persistent body still bakes the whole shape
    (``runtime_param_fields`` is empty there), so the same probe, lowered the same
    way, must move on each of the gfx942 runtime fields. Non-causal, because gfx950
    ragged accepts seqlen_q != seqlen_kv only without a causal mask, and each field
    is varied on its own. If that body goes runtime-shape too, this control has to
    move to whichever builder still bakes.
    """
    from kernels.gfx950.attention_dense import (
        Gfx950AttentionDenseSpec,
    )
    from kernels.gfx950.attention_dense import (
        build_attention_dense as build_gfx950,
    )

    base = Gfx950AttentionDenseSpec(
        batch=1,
        seqlen_q=4096,
        seqlen_kv=4096,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=False,
        dtype="fp16",
        block_n=64,
        persistent=True,
        ragged=True,
        num_persistent=256,
        persist_decode="qb_major",  # pinned: auto would flip with the shape
    )
    assert (
        base.runtime_param_fields == ()
    ), "the gfx950 ragged persistent control no longer bakes the shape -- move it"
    control = dict(
        batch=4, seqlen_q=2048, seqlen_kv=2048, num_query_heads=40, num_kv_heads=4
    )
    assert set(control) == _RUNTIME_PARAM_FIELDS

    def sha(spec):
        return _ir_body_sha(spec, arch="gfx950", build=build_gfx950)

    base_sha = sha(base)
    unmoved = [
        f
        for f, v in control.items()
        if sha(dataclasses.replace(base, **{f: v})) == base_sha
    ]
    assert not unmoved, f"the IR probe did not see baked {unmoved} on gfx950"


# --------------------------------------------------------------------------- #
# scope rejections -- each of these once reached the builder and raised, or (worse)
# built a silently wrong kernel
# --------------------------------------------------------------------------- #
def test_supports_rejects_non_gfx942():
    ok, why = supports_attention_dense(_spec(), arch="gfx950")
    assert not ok and "gfx942-only" in why


@pytest.mark.parametrize(
    "kw,marker",
    [
        # persistent and sliding_window are NOT here anymore -- both are supported
        # (persistent P4; sliding_window via start_tile prune + window mask). See
        # the persistent build/decode tests and the SWA coverage below. use_sinks
        # and ragged are supported too; see the sink and band tests below.
        (dict(varlen=True), "varlen"),
    ],
)
def test_supports_rejects_modes_deferred_to_later_phases(kw, marker):
    """P0 implements the default-grid uniform dense path only. These modes must be
    rejected by ``supports`` -- not merely by ``build`` -- or dispatch selects a spec
    it cannot build (``gfx942_dense.tuned_base_spec`` sets ragged=True for any non-256-multiple
    self-attention length, which is most real serving shapes)."""
    ok, why = supports_attention_dense(_spec(**kw), arch="gfx942")
    assert not ok, f"{marker} must be rejected at the supports layer"
    assert marker in why


_PAGED = dict(sliding_window=256, paged=True, block_size=16, num_kv_blocks=256)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_paged_is_supported_and_takes_the_dma_v_path(dtype):
    """Paged builds at both dtypes and resolves cfvst off by policy, so its name
    carries no ``cfvst0`` override tag. Its block-table arguments come right before
    the 12 stride arguments every body takes last; paged is a packed-only body."""
    spec = _spec(dtype=dtype, **_PAGED)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    assert not spec.resolved_use_cfvst()
    assert not spec.resolved_use_v_swizzle()
    assert "cfvst" not in gfx942_kernel_name(spec)
    assert not body_serves_strides(spec)
    params = [p.name for p in build_attention_dense(spec, arch="gfx942").params]
    assert params[-12:] == list(DENSE_STRIDE_NAMES)
    assert params[-15:-12] == ["block_tables", "kv_lens", "block_table_stride"]


def test_paged_rejects_forced_cfvst():
    ok, why = supports_attention_dense(
        _spec(dtype="fp16", use_cfvst=True, **_PAGED), arch="gfx942"
    )
    assert not ok and "paged" in why


def test_bottom_right_is_supported_without_a_window():
    """Bottom-right causal is the plain causal band shifted by seqlen_kv - seqlen_q;
    a window cannot shift with it, so that combination stays rejected."""
    common = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=4096,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_n=64,
        causal_bottom_right=True,
    )
    spec = AttentionDenseSpec(**common)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    assert "_br_" in _as_gfx942_spec(spec).kernel_name()
    build_attention_dense(spec, arch="gfx942")
    windowed = AttentionDenseSpec(**{**common, "sliding_window": 128})
    ok, why = supports_attention_dense(windowed, arch="gfx942")
    assert not ok
    assert "causal_bottom_right" in why


def test_bottom_right_serves_more_queries_than_keys_on_gfx942_only():
    """At seqlen_q > seqlen_kv the first rows see no key: the gfx942 body zeroes them
    (shifted row_has_key), so its spec admits the lengths; the gfx950 body does not,
    so the shared spec still refuses them there."""
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

    common = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=256,
        num_query_heads=4,
        num_kv_heads=1,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_n=64,
        causal_bottom_right=True,
    )
    spec = Gfx942AttentionDenseSpec(**common)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    with pytest.raises(ValueError, match="seqlen_q <= seqlen_kv"):
        Gfx950AttentionDenseSpec(**common)


def test_kv_segments_admission():
    """The KV-segment split runs on the default grid only, and tags the name."""
    base = dict(
        batch=1,
        seqlen_q=512,
        seqlen_kv=8192,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_m=128,
        block_n=64,
        causal_bottom_right=True,
    )
    spec = Gfx942AttentionDenseSpec(**base, kv_segments=4)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    assert spec.kernel_name().endswith("_kvs4")
    assert (
        attention_dense_grid(spec)[0]
        == 4 * attention_dense_grid(Gfx942AttentionDenseSpec(**base))[0]
    )
    for over in (
        {"persistent": True},
        {"use_sinks": True},
        {"emit_lse": True},
    ):
        bad = Gfx942AttentionDenseSpec(**{**base, **over}, kv_segments=4)
        ok, why = supports_attention_dense(bad, arch="gfx942")
        assert not ok and "kv_segments" in why, over
    ok, _ = supports_attention_dense(
        Gfx942AttentionDenseSpec(**base, kv_segments=0), arch="gfx942"
    )
    assert not ok


@pytest.mark.parametrize("block_n", [96, 160, 224])
def test_supports_rejects_block_n_not_dividing_the_query_tile(block_n):
    """``n_per = 256 // block_n`` floors in the causal KV clamp, so a block_n that
    does not divide the query tile silently DROPS the keys past the last whole
    sub-tile -- wrong numbers, no error."""
    ok, why = supports_attention_dense(
        _spec(block_n=block_n, seqlen_kv=block_n * 16), arch="gfx942"
    )
    assert not ok and "block_n" in why


def test_supports_rejects_block_n_larger_than_the_query_tile():
    """block_n > 256 makes n_per 0 -> zero-trip KV loop -> l == 0 -> rcp(0) -> NaN."""
    ok, why = supports_attention_dense(
        _spec(block_n=512, seqlen_kv=2048), arch="gfx942"
    )
    assert not ok and "block_n" in why


@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
def test_supports_accepts_window_past_seqlen_kv(persistent, use_sinks):
    """The last query block's window starts past seqlen_kv. Its rows see no key and
    the kernel writes 0 for them (the sink seed with sinks, the row_has_key store
    mask without), so the shape is admitted on both grids and builds."""
    spec = _spec(
        seqlen_q=1024,
        seqlen_kv=256,
        sliding_window=128,
        use_sinks=use_sinks,
        persistent=persistent,
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    build_attention_dense(spec, arch="gfx942")


def test_supports_accepts_sliding_window_in_range():
    """SWA + causal where the window stays within seqlen_kv is accepted."""
    ok, why = supports_attention_dense(
        _spec(seqlen_q=2048, seqlen_kv=2048, sliding_window=128), arch="gfx942"
    )
    assert ok, why


def test_supports_accepts_sinks_alone_and_with_sliding_window():
    for kw in (dict(), dict(sliding_window=128), dict(persistent=True)):
        ok, why = supports_attention_dense(_spec(use_sinks=True, **kw), arch="gfx942")
        assert ok, f"{kw}: {why}"


def _sink_seed_sites(kernel):
    """(region ops, index of the sink load, index of the KV loop) for every region
    holding a load from ``sink_ptr``, plus the total sink-load count."""
    sites, n_loads = [], 0

    def visit(ops):
        nonlocal n_loads
        loads = [
            i
            for i, o in enumerate(ops)
            if o.name == "memref.global_load_typed"
            and str(o.operands[0]) == "%sink_ptr"
        ]
        n_loads += len(loads)
        kv = [
            i
            for i, o in enumerate(ops)
            if o.name == "scf.for" and o.attrs.get("iv") == "%kt"
        ]
        for i in loads:
            sites.append((ops, i, kv))
        for o in ops:
            for region in getattr(o, "regions", ()):
                visit(region.ops)

    visit(kernel.body.ops)
    return sites, n_loads


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(head_size=64, dtype="fp16"),
        dict(sliding_window=128),
        dict(persistent=True, persist_decode="qb_major"),
        dict(persistent=True, persist_decode="hkv_major"),
    ],
    ids=["d128_bf16", "d64_fp16", "swa128", "persist_qbmaj", "persist_hkvmaj"],
)
def test_sink_seed_is_loaded_once_before_the_kv_loop(kw):
    """The sink seeds m/l exactly once per work item: one ``sink_ptr`` load, in the
    same region as the KV loop and before it. A load inside the KV loop (or inside
    the doubled 32x32x8 K steps it contains) would re-seed per tile and is the
    failure mode this guards. On the persistent grid the region is the grid-stride
    body, so ``hq`` is the per-work-item head."""
    kernel = build_attention_dense(_spec(use_sinks=True, **kw), arch="gfx942")
    sites, n_loads = _sink_seed_sites(kernel)
    assert n_loads == 1, f"expected one sink load, got {n_loads}"
    ops, i_load, kv = sites[0]
    assert len(kv) == 1, "sink load is not in the KV loop's region"
    assert i_load < kv[0], "sink load must precede the KV loop"
    # The loop-carried m/l inits are the seeds, not -inf / 0.
    loop = ops[kv[0]]
    m_init, l_init = (str(x) for x in loop.operands[3:5])
    seeded = {str(r) for o in ops[i_load : kv[0]] for r in getattr(o, "results", ())}
    assert m_init in seeded, f"m init {m_init} is not derived from the sink load"
    assert l_init in seeded, f"l init {l_init} is not the sink's 1.0"


def test_no_sinks_emits_no_sink_param_or_load():
    kernel = build_attention_dense(_spec(), arch="gfx942")
    assert "sink_ptr" not in [p.name for p in kernel.params]
    assert _sink_seed_sites(kernel)[1] == 0


# --------------------------------------------------------------------------- #
# the attention band: (left = sliding_window, right = right_bound) on the top-left
# diagonal, ragged / cross-attention lengths, and the empty-row zero output. Same
# fields, names and rejections as the gfx950 dense sibling.
# --------------------------------------------------------------------------- #
#   (sq, skv, window, right, ragged); right: -1 = unbounded (causal=False), 0 =
#   causal, R > 0 = lookahead.
_BAND_CASES = [
    pytest.param(1024, 512, 128, 0, False, id="causal-w128-1024x512-empty"),
    pytest.param(512, 1024, 128, 0, False, id="causal-w128-512x1024"),
    pytest.param(1024, 1024, 128, -1, False, id="left-only-w128-1024x1024"),
    pytest.param(1024, 512, 128, -1, False, id="left-only-w128-1024x512-empty"),
    pytest.param(1024, 1024, 128, 64, False, id="two-sided-w128-r64-1024x1024"),
    pytest.param(512, 1024, 192, 128, False, id="two-sided-w192-r128-512x1024"),
    pytest.param(1024, 1024, 0, 100, False, id="lookahead-r100-1024x1024"),
    pytest.param(1024, 512, 0, 300, False, id="lookahead-r300-1024x512"),
    pytest.param(512, 1024, 0, -1, False, id="full-512x1024"),
    pytest.param(1000, 1050, 0, -1, True, id="full-ragged-1000x1050"),
    pytest.param(1050, 1000, 0, -1, True, id="full-ragged-1050x1000"),
    pytest.param(300, 1234, 0, -1, True, id="full-ragged-300x1234"),
    pytest.param(1000, 1050, 0, 0, True, id="causal-ragged-1000x1050"),
    pytest.param(1050, 1000, 0, 0, True, id="causal-ragged-1050x1000"),
    pytest.param(1050, 1000, 0, 64, True, id="lookahead-ragged-1050x1000"),
]


def _band_spec(sq, skv, window, right, ragged, **kw):
    return _spec(
        seqlen_q=sq,
        seqlen_kv=skv,
        num_query_heads=16,
        num_kv_heads=4,
        causal=right >= 0,
        right_bound=max(right, 0),
        sliding_window=window,
        ragged=ragged,
        **kw,
    )


@pytest.mark.parametrize(
    "extra",
    [dict(), dict(use_sinks=True), dict(emit_lse=True)],
    ids=["plain", "sinks", "lse"],
)
@pytest.mark.parametrize("persistent", [False, True], ids=["default", "persist"])
@pytest.mark.parametrize("sq,skv,window,right,ragged", _BAND_CASES)
def test_band_matrix_is_supported_and_builds(
    sq, skv, window, right, ragged, persistent, extra
):
    """Every band builds on both grids, alone and with sinks or LSE (gfx950 accepts
    both with any band)."""
    spec = _band_spec(
        sq,
        skv,
        window,
        right,
        ragged,
        persistent=persistent,
        num_persistent=304,
        **extra,
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    kd = build_attention_dense(spec, arch="gfx942")
    name = gfx942_kernel_name(spec)
    assert kd.name == name
    assert ("_causal_" in name) == (right >= 0)
    assert ("_full_" in name) == (right < 0)
    assert (f"_rb{right}_" in name) == (right > 0)
    assert (f"_swa{window}_" in name) == (window > 0)
    assert ("_ragged_" in name) == ragged
    if ragged and not persistent:
        assert attention_dense_grid(spec)[0] == -(-sq // spec.block_m)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(right_bound=-1), "right_bound must be >= 0"),
        (dict(right_bound=64, causal=False), "requires causal=True"),
        (
            dict(seqlen_q=1000, seqlen_kv=1000, ragged=True, sliding_window=128),
            "sliding_window needs whole tiles",
        ),
        (
            dict(
                seqlen_q=2048, seqlen_kv=4096, causal_bottom_right=True, right_bound=64
            ),
            "right_bound > 0 is not supported with causal_bottom_right",
        ),
    ],
)
def test_band_rejections_match_gfx950(kw, match):
    """Illegal bands fail at construction with the gfx950 sibling's reasons; a
    lookahead on the bottom-right diagonal stays rejected, as on gfx950."""
    with pytest.raises(ValueError, match=match):
        _spec(**kw)


def test_band_names_are_distinct_and_default_name_is_unchanged():
    names = {
        "causal": gfx942_kernel_name(_band_spec(2048, 2048, 0, 0, False)),
        "full": gfx942_kernel_name(_band_spec(2048, 2048, 0, -1, False)),
        "causal_window": gfx942_kernel_name(_band_spec(2048, 2048, 256, 0, False)),
        "left_only": gfx942_kernel_name(_band_spec(2048, 2048, 256, -1, False)),
        "two_sided": gfx942_kernel_name(_band_spec(2048, 2048, 256, 64, False)),
        "lookahead": gfx942_kernel_name(_band_spec(2048, 2048, 0, 64, False)),
    }
    assert len(set(names.values())) == len(names), names
    assert "_rb" not in names["causal"]
    # Explicit right_bound=0 is the default spec: same name, same IR.
    assert _spec(right_bound=0) == _spec()
    assert gfx942_kernel_name(_spec(right_bound=0)) == gfx942_kernel_name(_spec())


def test_right_bound_moves_the_ir():
    assert _ir_body_sha(_spec(right_bound=64)) != _ir_body_sha(_spec())


@pytest.mark.parametrize(
    "kw",
    [
        dict(seqlen_q=1024, seqlen_kv=896, sliding_window=128),  # q=1023 is empty
        dict(seqlen_q=1024, seqlen_kv=768, sliding_window=128),
        dict(seqlen_q=1024, seqlen_kv=512, sliding_window=128, causal=False),
        dict(seqlen_q=1024, seqlen_kv=512, sliding_window=128, right_bound=64),
    ],
)
def test_keyless_rows_need_no_per_shape_guard(kw):
    """Rows with no visible key exist only with a window and seqlen_q > seqlen_kv +
    window - 1. The epilogue's row_has_key zeroes them from the runtime seqlen_kv (it
    reads right_bound too), so such a spec stays on the runtime path and builds the
    same kernel as a shape without keyless rows."""
    spec = _spec(**kw)
    assert spec.runtime_shape
    full = _spec(**{**kw, "seqlen_kv": kw["seqlen_q"]})
    assert _ir_body_sha(spec) == _ir_body_sha(full)


@pytest.mark.parametrize(
    "sq,skv,causal,kbound",
    [
        (1000, 1050, True, False),  # causal drops every padded key
        (1050, 1000, True, True),  # rows q >= seqlen_kv reach the padded keys
        (1000, 1050, False, True),  # no upper bound: padded keys need the mask
    ],
)
def test_ragged_key_pad_mask_and_store_guard(sq, skv, causal, kbound):
    import re

    spec = _spec(seqlen_q=sq, seqlen_kv=skv, causal=causal, ragged=True)
    ir = _lower(build_attention_dense(spec, arch="gfx942"))
    n_kmask = len(re.findall(rf"icmp slt i32 %\S+, {skv}\b", ir))
    n_store = len(re.findall(rf"icmp slt i32 %\S+, {sq}\b", ir))
    assert n_kmask == (32 if kbound else 0)  # N_SUB (2) x 16 score registers
    assert n_store == 1  # one guarded O store per work item


def test_supports_rejects_over_budget_lds():
    """Naive-V D128/BF16 with block_n=128 needs 2*128*(128+8)*2 = 69632 B,
    exceeding the 64 KiB gfx942 LDS capacity.
    Without this gate it reaches comgr and dies with an opaque CODEGEN abort.

    The pad is set EXPLICITLY on the spec rather than inherited from the field default:
    the arithmetic above is what makes this spec over-budget, and at ``lds_row_pad=0``
    the same spec lands on exactly 65536 B -- which is NOT ``> capacity``, so the gate
    flips to ACCEPT and this test's premise would silently invert into a tautology.
    The pad=0 boundary is pinned deliberately in the test below.
    """
    spec = _spec(
        block_n=128, head_size=128, dtype="bf16", lds_row_pad=8, use_cfvst=False
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert not ok and "LDS" in why
    # the arithmetic the rejection rests on, spelled out so a capacity/pad change is loud
    assert "69632" in why, why


def test_lds_budget_boundary_is_accepted_at_exactly_capacity():
    """The gate is ``> capacity``, so a footprint of EXACTLY 65536 B is legal.

    Same bn128/D128/bf16 spec as above with ``lds_row_pad=0``: K and V are each
    128*128*2 = 32768 B, totalling exactly the gfx942 LDS capacity. Determined from
    the code, not assumed -- and it is the CORRECT answer: LDS is allocated in whole,
    a workgroup that uses all 65536 B is legal (it just pins 1 WG/CU), and the emitted
    ``addrspace(3)`` pool really is 65536 B (asserted in the LDS-pool test file).
    Pinned here so the pad-value sweep cannot flip the gate's boundary semantics by
    accident, and so the over-budget test above keeps a real margin.
    """
    from kernels.common.attention_arch import attention_lds_capacity_bytes
    from kernels.gfx942.attention_dense import _lds_bytes

    spec = _spec(
        block_n=128,
        head_size=128,
        dtype="bf16",
        lds_row_pad=0,
        use_cfvst=False,
        lds_num_buffers=1,
    )
    capacity = attention_lds_capacity_bytes("gfx942")
    assert _lds_bytes(spec) == capacity, "premise: exactly at capacity"
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, f"a footprint of exactly {capacity} B must be accepted: {why}"
    # supports() => build() must hold at the boundary too.
    assert build_attention_dense(spec, arch="gfx942") is not None


# --------------------------------------------------------------------------- #
# Opt-in K-only double buffering / V register prefetch on the BF16 D128 CFVST
# body. lds_num_buffers=1 stays byte-for-byte upstream for existing configurations.
# --------------------------------------------------------------------------- #
def test_bf16_cfvst_kdb_vpf_are_separate_opt_in_variants():
    persistent = dict(persistent=True, num_persistent=304)
    baseline = _spec(**persistent)
    cfvst_off = _spec(use_cfvst=False, **persistent)
    kdb_only = _spec(lds_num_buffers=2, **persistent)
    vpf_only = _spec(v_reg_prefetch=True, **persistent)
    combined = _spec(lds_num_buffers=2, v_reg_prefetch=True, **persistent)
    fp16 = _spec(dtype="fp16", **persistent)

    assert baseline.resolved_use_cfvst()
    assert not _use_kdb(baseline) and not _use_vpf(baseline)
    assert not cfvst_off.resolved_use_cfvst()
    assert _use_kdb(kdb_only) and not _use_vpf(kdb_only)
    assert not _use_kdb(vpf_only) and _use_vpf(vpf_only)
    assert _use_kdb(combined) and _use_vpf(combined)
    assert fp16.resolved_use_cfvst()
    assert not _use_kdb(fp16) and not _use_vpf(fp16)

    assert not cfvst_off.resolved_use_v_swizzle()
    for spec in (baseline, kdb_only, vpf_only, combined):
        assert spec.resolved_v_row_pad() == 0
        assert spec.resolved_use_v_swizzle()

    cases = (baseline, cfvst_off, kdb_only, vpf_only, combined, fp16)
    names = {gfx942_kernel_name(spec) for spec in cases}
    assert len(names) == len(cases), "distinct variants must not share a cache name"
    assert "_kdb1" not in gfx942_kernel_name(baseline)
    assert "_vpf1" not in gfx942_kernel_name(baseline)
    assert "_kdb1" in gfx942_kernel_name(kdb_only)
    assert "_vpf1" not in gfx942_kernel_name(kdb_only)
    assert "_kdb1" not in gfx942_kernel_name(vpf_only)
    assert "_vpf1" in gfx942_kernel_name(vpf_only)
    assert "_kdb1" in gfx942_kernel_name(combined)
    assert "_vpf1" in gfx942_kernel_name(combined)
    assert "_kdb1" not in gfx942_kernel_name(fp16)
    assert "_vpf1" not in gfx942_kernel_name(fp16)

    for spec in cases:
        ok, reason = supports_attention_dense(spec, arch="gfx942")
        assert ok, reason
        built = build_attention_dense(spec, arch="gfx942")
        assert built.name == gfx942_kernel_name(spec)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_cfvst": True, "lds_num_buffers": 2},
        {"use_cfvst": True, "v_reg_prefetch": True},
        {"use_cfvst": True, "lds_num_buffers": 2, "v_reg_prefetch": True},
    ],
)
def test_cfvst_kdb_vpf_pipeline_requires_persistent(overrides):
    spec = _spec(persistent=False, **overrides)
    ok, reason = supports_attention_dense(spec, arch="gfx942")
    assert not ok and "persistent=True" in reason, reason
    with pytest.raises(ValueError, match="unsupported gfx942 attention_dense spec"):
        build_attention_dense(spec, arch="gfx942")


@pytest.mark.parametrize(
    "overrides, expected_bytes",
    [
        ({"use_cfvst": False}, 34816),  # naive V, K[1, 64, 136] + V[1, 64, 136]
        ({}, 33792),  # K[1, 64, 136] + V^T[128, 64]
        (
            {
                "lds_num_buffers": 2,
                "persistent": True,
                "num_persistent": 304,
            },
            51200,
        ),
        (
            {
                "v_reg_prefetch": True,
                "persistent": True,
                "num_persistent": 304,
            },
            33792,
        ),
        (
            {
                "lds_num_buffers": 2,
                "v_reg_prefetch": True,
                "persistent": True,
                "num_persistent": 304,
            },
            51200,
        ),
        ({"dtype": "fp16"}, 33792),  # unchanged upstream FP16 CFVST
    ],
    ids=[
        "bf16-naive",
        "bf16-cfvst",
        "bf16-kdb",
        "bf16-vpf",
        "bf16-kdb-vpf",
        "fp16-upstream",
    ],
)
def test_cfvst_kdb_vpf_lds_budgets(overrides, expected_bytes):
    spec = _spec(**overrides)
    ok, reason = supports_attention_dense(spec, arch="gfx942")
    assert ok, reason
    assert _lds_bytes(spec) == expected_bytes


@pytest.mark.parametrize(
    "overrides, expected_message",
    [
        (
            {"use_cfvst": "false"},
            bool_flag_refusal(
                "use_cfvst", "false", what="Gfx942AttentionDenseSpec", allow_none=True
            ),
        ),
        (
            {"use_cfvst": 1},
            bool_flag_refusal(
                "use_cfvst", 1, what="Gfx942AttentionDenseSpec", allow_none=True
            ),
        ),
        (
            {"lds_num_buffers": 2.0},
            "lds_num_buffers must be an int, got float",
        ),
        (
            {"lds_num_buffers": True},
            "lds_num_buffers must be an int, got bool",
        ),
        (
            {"v_reg_prefetch": "false"},
            bool_flag_refusal(
                "v_reg_prefetch", "false", what="Gfx942AttentionDenseSpec"
            ),
        ),
        (
            {"v_reg_prefetch": 1},
            bool_flag_refusal("v_reg_prefetch", 1, what="Gfx942AttentionDenseSpec"),
        ),
        (
            {"v_reg_prefetch": None},
            bool_flag_refusal("v_reg_prefetch", None, what="Gfx942AttentionDenseSpec"),
        ),
    ],
    ids=[
        "cfvst-str",
        "cfvst-int",
        "nbuf-float",
        "nbuf-bool",
        "vpf-str",
        "vpf-int",
        "vpf-none",
    ],
)
def test_cfvst_kdb_vpf_knobs_reject_non_exact_types(overrides, expected_message):
    """Invalid knob types must raise parameter-specific ValueErrors."""
    with pytest.raises(ValueError) as exc_info:
        _spec(**overrides)

    assert type(exc_info.value) is ValueError
    assert str(exc_info.value) == expected_message


@pytest.mark.parametrize("value", ["false", 1, None], ids=["str", "int", "none"])
def test_qk_lookahead_rejects_non_exact_types(value):
    """bool("false") is True, so a truthy qk_lookahead must raise, not build the
    lookahead kernel."""
    with pytest.raises(ValueError) as exc_info:
        _spec(qk_lookahead=value)
    assert type(exc_info.value) is ValueError
    assert str(exc_info.value) == bool_flag_refusal(
        "qk_lookahead", value, what="Gfx942AttentionDenseSpec"
    )


def test_cfvst_kdb_vpf_rejects_over_budget_lds():
    """Two K slots and one transposed V slot exceed 64 KiB with a wide K row pad.

    lds_num_buffers=2 is gated to block_n=64, so the budget is reached through the
    K pad: lds_row_pad=64 lands exactly on 65536 B (accepted), 68 is over."""
    spec = _spec(
        block_n=64,
        head_size=128,
        dtype="bf16",
        lds_row_pad=68,
        use_cfvst=True,
        lds_num_buffers=2,
        persistent=True,
        num_persistent=304,
    )
    # 2 * 64 * (128 + 68) * 2 + 128 * 64 * 2 = 66560 B.
    assert _lds_bytes(spec) == 66560
    ok, _ = supports_attention_dense(
        dataclasses.replace(spec, lds_row_pad=64), arch="gfx942"
    )
    assert ok, "65536 B is exactly the gfx942 LDS capacity and must fit"
    ok, reason = supports_attention_dense(spec, arch="gfx942")
    assert not ok and "LDS" in reason, reason
    with pytest.raises(ValueError, match="unsupported gfx942 attention_dense spec"):
        build_attention_dense(spec, arch="gfx942")


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_cfvst": False, "lds_num_buffers": 2},  # no CFVST
        {"use_cfvst": False, "v_reg_prefetch": True},  # no CFVST
        {"dtype": "fp16", "lds_num_buffers": 2},
        {"dtype": "fp16", "v_reg_prefetch": True},
        {"lds_num_buffers": 2, "causal": False},
        {"lds_num_buffers": 2, "causal_bottom_right": True},
        {"lds_num_buffers": 2, "sliding_window": 128},
        {"lds_num_buffers": 2, "use_sinks": True},
        {
            "lds_num_buffers": 2,
            "use_sinks": True,
            "emit_lse": True,
            "persistent": True,
            "num_persistent": 304,
        },
        {"lds_num_buffers": 2, "block_n": 32},  # gated to 64
        {"v_reg_prefetch": True, "block_n": 32},
        {"v_reg_prefetch": True, "sliding_window": 128},
        {"lds_num_buffers": 3},
    ],
)
def test_cfvst_kdb_vpf_rejects_unsupported_modes(overrides):
    spec = _spec(**{"persistent": True, "num_persistent": 304, **overrides})
    ok, reason = supports_attention_dense(spec, arch="gfx942")
    assert not ok and reason, (overrides, reason)
    with pytest.raises(ValueError, match="unsupported gfx942 attention_dense spec"):
        build_attention_dense(spec, arch="gfx942")


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("diag_split", [False, True])
def test_bf16_cfvst_supported_accepts_the_cohort(persistent, diag_split):
    """bf16_cfvst_supported is the single KDB/VPF cohort definition: BF16 D128
    top-left causal, with or without causal_diag_split. On the persistent grid the
    pipeline gate in supports_attention_dense admits these specs."""
    spec = _spec(persistent=persistent, causal_diag_split=diag_split)
    assert spec.dtype == "bf16" and spec.head_size == 128 and spec.causal
    assert bf16_cfvst_supported(spec)
    if persistent:
        ok, why = supports_attention_dense(
            dataclasses.replace(spec, num_persistent=304, lds_num_buffers=2),
            arch="gfx942",
        )
        assert ok, why


@pytest.mark.parametrize(
    "change",
    [
        {"head_size": 64},
        {"causal": False},
        {"causal_bottom_right": True},
        {"sliding_window": 256},
        {"use_sinks": True},
    ],
    ids=["d64", "non_causal", "bottom_right", "sliding_window", "sinks"],
)
def test_bf16_cfvst_supported_rejects_each_broken_condition(change):
    """Breaking any one cohort condition leaves the predicate false, and the gate
    then refuses lds_num_buffers=2 rather than building it."""
    cohort = _spec(persistent=True, num_persistent=304)
    assert bf16_cfvst_supported(cohort)
    spec = dataclasses.replace(cohort, **change)
    assert not bf16_cfvst_supported(spec)
    ok, why = supports_attention_dense(
        dataclasses.replace(spec, lds_num_buffers=2), arch="gfx942"
    )
    assert not ok and why


def test_bf16_cfvst_supported_is_bf16_only():
    """FP16 D128 is outside the BF16 cohort; its CFVST stays policy-driven."""
    spec = _spec(dtype="fp16")
    assert not bf16_cfvst_supported(spec)
    assert spec.resolved_use_cfvst()


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_cfvst": True, "lds_num_buffers": 2},
        {"use_cfvst": True, "v_reg_prefetch": True},
        {
            "use_cfvst": True,
            "lds_num_buffers": 2,
            "v_reg_prefetch": True,
        },
    ],
    ids=["kdb", "vpf", "kdb_vpf"],
)
@pytest.mark.parametrize(
    "decode",
    ["qb_major", "bt_hkv_minor"],
)
def test_cfvst_kdb_vpf_accepts_causal_diag_split(overrides, decode):
    spec = _spec(
        persistent=True,
        num_persistent=304,
        persist_decode=decode,
        causal_diag_split=True,
        **overrides,
    )

    ok, reason = supports_attention_dense(spec, arch="gfx942")
    assert ok, reason

    kernel = build_attention_dense(spec, arch="gfx942")
    assert kernel.name == gfx942_kernel_name(spec)
    assert "_dsplit" in kernel.name

    unsplit = dataclasses.replace(spec, causal_diag_split=False)
    assert gfx942_kernel_name(unsplit) != kernel.name


@pytest.mark.parametrize("decode", ["qb_major", "bt_hkv_minor"])
def test_cfvst_full_pad4_dsplit_winner_is_supported_and_distinct(decode):
    """The exact opt-in KDB+VPF+pad4+split combination stays buildable."""
    spec = _spec(
        persistent=True,
        num_persistent=304,
        persist_decode=decode,
        lds_num_buffers=2,
        v_reg_prefetch=True,
        lds_row_pad=4,
        causal_diag_split=True,
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    name = gfx942_kernel_name(spec)
    assert all(tag in name for tag in ("kdb1", "vpf1", "krowpad4", "dsplit"))
    assert _lds_bytes(spec) == 50176
    kernel = build_attention_dense(spec, arch="gfx942")
    assert kernel.name == name
    assert (
        gfx942_kernel_name(dataclasses.replace(spec, causal_diag_split=False)) != name
    )


@pytest.mark.parametrize(
    "lds_num_buffers,v_reg_prefetch", [(2, False), (1, True), (2, True)]
)
@pytest.mark.parametrize("diag_split", [False, True])
def test_cfvst_pipeline_loop_keeps_lds_handoff_barriers(
    lds_num_buffers, v_reg_prefetch, diag_split
):
    """Both the split and unsplit pipeline keep cross-wave overwrite/publication guards.

    This examines emitted builder operations, not source-text substrings. Numeric
    concurrency tests remain necessary because a correct-looking barrier sequence
    alone cannot prove all scheduling races absent on the GPU.
    """
    spec = _spec(
        persistent=True,
        num_persistent=3,
        num_query_heads=16,
        num_kv_heads=4,
        seqlen_q=512,
        seqlen_kv=512,
        use_cfvst=True,
        lds_num_buffers=lds_num_buffers,
        v_reg_prefetch=v_reg_prefetch,
        causal_diag_split=diag_split,
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    kernel = build_attention_dense(spec, arch="gfx942")

    def walk(op):
        yield op
        for region in getattr(op, "regions", ()):
            for child in region.ops:
                yield from walk(child)

    loops = [
        op
        for root in kernel.body.ops
        for op in walk(root)
        if op.name == "scf.for" and op.attrs.get("elide_trailing_barrier") is False
    ]
    assert len(loops) >= (2 if diag_split else 1)
    for loop in loops:
        names = [op.name for op in loop.regions[0].ops]
        assert names[-2:] == ["tile.sync_lds_only", "scf.yield"], names
        assert names.count("tile.sync_lds_only") >= 2, names
        # Current V LDS is single-buffered. Next-tile publication is after
        # current-tile read completion, and waits for the next V/K VMEM loads.
        first_guard = names.index("tile.sync_lds_only")
        drain = names.index("tile.s_waitcnt", first_guard)
        final_publish = len(names) - 2
        assert first_guard < drain < final_publish, names


def _qkla_spec(**overrides):
    """A legal qk_lookahead spec on the xcd_local decode, with ``overrides``."""
    return _spec(
        **{
            "qk_lookahead": True,
            "persist_decode": "xcd_local",
            "num_query_heads": 32,
            **_QKLA_SCOPE,
            **overrides,
        }
    )


_QKLA_PIPELINE_MESSAGE = (
    "qk_lookahead is built on the KDB/VPF pipeline: it needs lds_num_buffers=2, "
    "v_reg_prefetch, CFVST with the V swizzle and causal_diag_split"
)
_KDB_VPF_COHORT_MESSAGE = (
    "NOT_YET_IMPLEMENTED: lds_num_buffers=2 or v_reg_prefetch=True requires "
    "persistent=True, bf16 D128 top-left causal CFVST at block_n=64, without "
    "sliding_window, sinks, right_bound or ragged lengths"
)
_QKLA_LDS_MESSAGE = (
    "qk_lookahead needs lds_row_pad=0 and v_row_pad=0: its two K and two V^T "
    "slots fill the 64 KiB LDS"
)
_QKLA_SCHEDULE_MESSAGE = (
    "qk_lookahead places every MFMA and VALU op itself: iglp, pv_priority and "
    "pv_sched_fence_mask are exclusive with it"
)
_QKLA_SCOPE_MESSAGE = (
    "NOT_YET_IMPLEMENTED: qk_lookahead supports block_m 256 only, without LSE, "
    "paging or KV segments"
)


# Modes the KDB/VPF gate refuses first (window, sinks, non-causal, bottom-right,
# block_n, dtype) are covered by test_cfvst_kdb_vpf_rejects_unsupported_modes;
# paged is refused by the persistent builder. These reach the qk_lookahead checks.
@pytest.mark.parametrize(
    "overrides,expected_message",
    [
        ({"emit_lse": True}, _QKLA_SCOPE_MESSAGE),
        ({"kv_segments": 2}, _QKLA_SCOPE_MESSAGE),
        ({"iglp": True}, _QKLA_SCHEDULE_MESSAGE),
        ({"pv_priority": 1}, _QKLA_SCHEDULE_MESSAGE),
        ({"pv_sched_fence_mask": 0}, _QKLA_SCHEDULE_MESSAGE),
        ({"block_m": 128}, _QKLA_SCOPE_MESSAGE),
        ({"lds_num_buffers": 1}, _QKLA_PIPELINE_MESSAGE),
        ({"v_reg_prefetch": False}, _QKLA_PIPELINE_MESSAGE),
        ({"causal_diag_split": False}, _QKLA_PIPELINE_MESSAGE),
        (
            {"waves_per_eu": 3},
            "qk_lookahead fills the 64 KiB LDS with 8 waves (2 waves/SIMD on gfx942), "
            "so waves_per_eu=3 exceeds the hardware cap",
        ),
        ({"lds_row_pad": 4}, _QKLA_LDS_MESSAGE),
        ({"use_v_swizzle": False}, _QKLA_PIPELINE_MESSAGE),
        # V^T row 128 keeps the swizzle legal; only the v_row_pad=0 clause refuses
        # it, before the LDS budget would.
        ({"v_row_pad": 64}, _QKLA_LDS_MESSAGE),
        ({"v_row_pad": 8, "use_v_swizzle": False}, _QKLA_PIPELINE_MESSAGE),
        ({"use_cfvst": False}, _KDB_VPF_COHORT_MESSAGE),
        # The KDB/VPF pipeline is not validated on the lookahead band, and its V
        # loads would read past K/V on a ragged last tile.
        ({"right_bound": 64}, _KDB_VPF_COHORT_MESSAGE),
        ({"ragged": True}, _KDB_VPF_COHORT_MESSAGE),
        (
            {"o_store_width": 2},
            (
                "o_store_width=2 is rejected with qk_lookahead: it stores O "
                "through LDS and does not read o_store_width"
            ),
        ),
    ],
    ids=[
        "lse",
        "kv_segments",
        "iglp",
        "pv_priority",
        "pv_fence",
        "block_m128",
        "no_kdb",
        "no_vpf",
        "no_diag_split",
        "wpe3",
        "row_pad4",
        "no_swizzle",
        "v_row_pad64",
        "v_row_pad8_no_swizzle",
        "no_cfvst",
        "right_bound",
        "ragged",
        "o_store_width2",
    ],
)
def test_qk_lookahead_rejects_unsupported_modes(overrides, expected_message):
    assert supports_attention_dense(_qkla_spec(), arch="gfx942")[0]
    ok, reason = supports_attention_dense(_qkla_spec(**overrides), arch="gfx942")
    assert not ok
    assert reason == expected_message
    with pytest.raises(ValueError, match="unsupported gfx942 attention_dense spec"):
        build_attention_dense(_qkla_spec(**overrides), arch="gfx942")


@pytest.mark.parametrize(
    "decode", ["auto", "qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz"]
)
def test_qk_lookahead_is_legal_on_every_persistent_decode(decode):
    """Every persistent decode feeds the same work-item body, so the gate accepts
    qk_lookahead on each one (only dispatch keeps it to xcd_local) and it builds."""
    assert sorted(Gfx942AttentionDenseSpec.supported_persist_decodes()) == sorted(
        {"auto", "qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz", "xcd_local"}
    )
    spec = _qkla_spec(persist_decode=decode)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    assert build_attention_dense(spec, arch="gfx942") is not None


_XCD_LOCAL_SPEC = {
    "persistent": True,
    "num_persistent": 304,
    "persist_decode": "xcd_local",
    "num_query_heads": 32,
    "num_kv_heads": 8,
}


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_query_heads": 36, "num_kv_heads": 4},
        {"num_persistent": 300},
        {"chiplet_num_xcds": 6},
    ],
    ids=["hq36", "np300", "xcds6"],
)
def test_xcd_local_rejects_each_unsupported_layout(overrides):
    """xcd_local splits the Q heads and the CTAs evenly over the XCDs, so each
    count that chiplet_num_xcds does not divide rejects a spec on its own, and the
    message reports the values received."""
    _spec(**_XCD_LOCAL_SPEC)  # the reference layout is accepted
    kw = {**_XCD_LOCAL_SPEC, **overrides}
    expected = (
        "xcd_local needs num_query_heads and num_persistent divisible by "
        f"chiplet_num_xcds {kw.get('chiplet_num_xcds', 8)}, got num_query_heads "
        f"{kw['num_query_heads']}, num_persistent {kw['num_persistent']}"
    )
    with pytest.raises(ValueError) as err:
        _spec(**kw)
    assert str(err.value) == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"chiplet_num_xcds": 4},
        {"num_persistent": 64},
        {"num_query_heads": 64},
        {"num_kv_heads": 4},
    ],
    ids=["xcds4", "np64", "hq64", "hkv4"],
)
def test_xcd_local_accepts_other_layouts(overrides):
    """The XCD count, CTA count and head counts only move the balance, so a
    layout off the reference one still builds (its decode coverage is
    ``test_attention_dense_decode.test_xcd_local_covers_every_item_on_any_layout``)."""
    spec = _spec(**{**_XCD_LOCAL_SPEC, **overrides})
    assert spec.resolved_persist_decode == "xcd_local"
    build_attention_dense(spec, arch="gfx942")


# Every builder op that lowers to an s_barrier.
_BARRIER_OPS = frozenset(
    ("tile.sync", "tile.sync_lds_only", "tile.sync_half_block", "tile.s_barrier_bare")
)


def test_qk_lookahead_tile_loops_keep_one_lds_handoff_barrier():
    """Both diagonal-split tile loops (masked and unmasked) end each tile with a
    VMEM drain and one LDS barrier before the next tile reuses the slots, and hold
    no other barrier of any kind, in the loop body or a region nested in it.

    This examines emitted builder operations; the numeric tests cover the races a
    correct-looking barrier sequence cannot rule out.
    """
    kernel = build_attention_dense(_qkla_spec(), arch="gfx942")

    def walk(op):
        yield op
        for region in getattr(op, "regions", ()):
            for child in region.ops:
                yield from walk(child)

    loops = [
        op
        for root in kernel.body.ops
        for op in walk(root)
        if op.name == "scf.for" and op.attrs.get("elide_trailing_barrier") is False
    ]
    assert len(loops) == 2
    for loop in loops:
        names = [op.name for op in loop.regions[0].ops]
        assert names[-3:] == ["tile.s_waitcnt", "tile.sync_lds_only", "scf.yield"]
        barriers = [
            op.name
            for child in loop.regions[0].ops
            for op in walk(child)
            if op.name in _BARRIER_OPS
        ]
        assert barriers == ["tile.sync_lds_only"], barriers


def _starved_pacer(starve: int):
    """A DeadlinePacer whose ``starve``-th instance (0: tile j's Region B head,
    1: PV(j)) places no transcendental unit in any chunk."""
    from rocke.helpers.schedule import DeadlinePacer

    made = []

    class Starved(DeadlinePacer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.starved = len(made) == starve
            made.append(self)

        def fill_trans(self, si, allowed=None, only_if_due=False):
            if self.starved:
                return 0
            return super().fill_trans(si, allowed, only_if_due)

    return Starved


@pytest.mark.parametrize(
    "starve,message",
    [
        (0, r"^qk_lookahead: a Region B exp missed its MFMA$"),
        (1, r"^qk_lookahead: P pack \d+ late$"),
    ],
    ids=["region-b-exp", "pv-pack-late"],
)
def test_qk_lookahead_schedule_refuses_an_unplaced_exp(monkeypatch, starve, message):
    """The builder's schedule checks fire instead of emitting a wrong body: a pacer
    that places none of Region B's exps fails the Region B check, and one that
    places none of PV(j)'s leaves a P pack late for its PV MFMA."""
    import kernels.gfx942.attention_dense as gfx942_dense

    monkeypatch.setattr(gfx942_dense, "DeadlinePacer", _starved_pacer(starve))
    with pytest.raises(AssertionError, match=message):
        build_attention_dense(_qkla_spec(), arch="gfx942")


@pytest.mark.parametrize(
    "request_changes,knobs",
    [
        ({}, {"use_cfvst": True, "persistent": False, "lds_num_buffers": 2}),
        ({}, {"use_cfvst": True, "persistent": False, "v_reg_prefetch": True}),
        (
            {},
            {
                "use_cfvst": True,
                "persistent": True,
                "lds_num_buffers": 2,
                "block_n": 32,
            },
        ),
        ({"dtype": "fp16"}, {"persistent": True, "lds_num_buffers": 2}),
        ({}, {"use_cfvst": False, "persistent": True, "lds_num_buffers": 2}),
    ],
    ids=[
        "kdb_nonpersistent",
        "vpf_nonpersistent",
        "kdb_bn32",
        "fp16_kdb",
        "kdb_without_cfvst",
    ],
)
def test_cfvst_pipeline_invalid_explicit_dispatch_is_rejected(request_changes, knobs):
    """Illegal modes must be rejected through tuning selection, not only support()."""
    from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

    req_kwargs = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=2048,
        seqlen_k=2048,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=1,
    )
    req_kwargs.update(request_changes)
    with pytest.raises(ValueError):
        tuning_spec_with_knobs(AttentionRequest(**req_kwargs), "gfx942_dense", knobs)


def test_cfvst_full_pad4_dsplit_reachable_by_explicit_tuning():
    """Real dispatch tuning selection reaches the measured combined configuration."""
    from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

    req = AttentionRequest(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=4096,
        seqlen_k=4096,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=1,
    )
    selected = tuning_spec_with_knobs(
        req,
        "gfx942_dense",
        {
            "persistent": True,
            "use_cfvst": True,
            "lds_num_buffers": 2,
            "v_reg_prefetch": True,
            "lds_row_pad": 4,
            "causal_diag_split": True,
        },
    )
    spec = selected.kernel_spec
    assert spec.persistent and spec.resolved_use_cfvst()
    assert (spec.lds_num_buffers, spec.v_reg_prefetch, spec.lds_row_pad) == (2, True, 4)
    assert spec.causal_diag_split and spec.block_n == 64
    assert supports_attention_dense(spec, arch="gfx942")[0]
    assert build_attention_dense(spec, arch="gfx942").name == gfx942_kernel_name(spec)


def test_supports_accepts_lds_budget_that_fits():
    # Same block_n at D64 halves the footprint (unpadded rows) and must still pass.
    ok, why = supports_attention_dense(_spec(block_n=128, head_size=64), arch="gfx942")
    assert ok, why


@pytest.mark.parametrize(
    "kw,limit",
    [
        # K/V buffer-resource num_records is an i32 (bytes). Hq=Hkv=8 keeps
        # qo_elems at 2**30 so ONLY the K/V check can fire -- otherwise this
        # passes merely because K/V happens to be checked before Q/O.
        (
            dict(
                batch=64,
                seqlen_q=16384,
                seqlen_kv=16384,
                num_query_heads=8,
                num_kv_heads=8,
            ),
            "K/V",
        ),
        # Q/O use raw 32-bit element offsets with NO hardware bounds clamp.
        (dict(batch=16, seqlen_q=8192, seqlen_kv=8192, num_query_heads=128), "Q/O"),
    ],
)
def test_supports_rejects_extents_past_32_bit_addressing(kw, limit):
    ok, why = supports_attention_dense(_spec(**kw), arch="gfx942")
    assert not ok and limit in why


def test_dataclass_rejects_out_of_scope_headsize():
    """D256 is served by its own wide-atom candidates. The dataclass is the stricter
    guard -- it rejects at construction, before ``supports_attention_dense`` is
    reachable."""
    with pytest.raises(ValueError, match=r"head_size must be 64 or 128"):
        _spec(head_size=256)


def test_dataclass_rejects_nondividing_block_m():
    """A partial query tile would read and write Q/O out of bounds.

    block_m=320 is otherwise wave-aligned, divisible by block_n, and within the
    workgroup limit; seqlen_q=2048 not being divisible by it is the rejecting
    condition this case preserves.
    """
    with pytest.raises(ValueError, match=r"multiple of block_m=320"):
        _spec(seqlen_q=2048, block_m=320)


@pytest.mark.parametrize(
    "field,value",
    (("wide_lds_dma", True), ("lds_v_row_pad", 32)),
)
def test_gfx942_type_rejects_gfx950_only_fields(field, value):
    with pytest.raises(TypeError, match=field):
        _spec(**{field: value})


@pytest.mark.parametrize("decode", ("gqa_pair", "gqa_pair_2phase"))
def test_gfx942_type_rejects_gfx950_only_decodes(decode):
    with pytest.raises(ValueError, match="persist_decode"):
        _spec(persist_decode=decode)


def test_gfx942_support_rejects_concrete_gfx950_spec():
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec

    gfx950_spec = Gfx950AttentionDenseSpec(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
    )
    ok, why = supports_attention_dense(gfx950_spec, arch="gfx942")
    assert not ok
    assert "cannot promote" in why


def test_gfx942_auto_decode_cannot_leak_to_gqa_pair():
    spec = _spec(
        seqlen_q=9728,
        seqlen_kv=9728,
        persistent=True,
        num_persistent=304,
        persist_decode="auto",
    )
    assert spec.resolved_persist_decode == "bt_hkv_minor"
    assert "bthkvmin" in spec.kernel_name()
    assert "gqapair" not in spec.kernel_name()


def test_bias_x4_policy_ignores_runtime_shape_fields():
    """_use_bias_x4 takes the whole spec, but the kernel name and the cache key drop
    runtime_param_fields; a verdict that read one would put two bias bodies under
    one symbol and one launcher slot."""
    from kernels.gfx942.attention_dense import _use_bias_x4

    for grid in ({}, {"persistent": True, "num_persistent": 304}):
        for lse in (False, True):
            base = Gfx942AttentionDenseSpec(
                batch=1,
                seqlen_q=512,
                seqlen_kv=512,
                num_query_heads=32,
                num_kv_heads=8,
                head_size=128,
                causal=True,
                dtype="bf16",
                emit_lse=lse,
                use_additive_bias=True,
                **grid,
            )
            assert base.runtime_param_fields  # the runtime-shape path
            for k in (2, 8, 64):
                moved = dataclasses.replace(
                    base,
                    **{f: k * getattr(base, f) for f in base.runtime_param_fields},
                )
                assert _use_bias_x4(moved) == _use_bias_x4(base), (grid, lse, k)


# --------------------------------------------------------------------------- #
# the contract: supports is the single gate
# --------------------------------------------------------------------------- #

# Fields deliberately left ungated. Recorded rather than assumed so that adding a
# gate (or forgetting one) is a visible, reviewed decision.
#   use_exp2_fast: numerically safe in both directions here (both softmax args are
#     always <= 0), so it is a perf A/B, not a correctness or tile-exactness
#     hazard. Gating it would make the config unsweepable.
#   emit_lse: an optional extra output, legal on every config the body accepts.
#   right_bound: every illegal value (negative, or > 0 with causal=False / varlen /
#     paged) is rejected by the dataclass at construction, before supports() runs;
#     every constructible value builds. Covered by the band rejection tests below.
#   use_bias_x4: its one illegal value, a non-None choice with the bias off, fails in
#     __post_init__ before supports() runs; both forms are legal on every bias body.
_TUNING_FIELDS_WITHOUT_A_REJECTED_REGION = frozenset(
    {"use_exp2_fast", "emit_lse", "right_bound", "use_bias_x4"}
)

# Rows are kwargs for a single :class:`Gfx942AttentionDenseSpec` -- there is one spec
# and one builder signature, so the shared and gfx942-private knobs go in the same
# dict. The private half is NOT optional decoration: supports_attention_dense
# validates those fields too, so the contract "supports => build" has to be exercised
# on the knobs a sweep harness will actually turn. Every private field gets at least
# two rows -- its default (or a second accepted value) and one that must land in the
# REJECTED region -- so a new gate, or a gate that silently stops firing, shows up
# here. The fields with no rejected region by design, and why, are recorded once
# at _TUNING_FIELDS_WITHOUT_A_REJECTED_REGION above.
#
# Rows must be CONSTRUCTIBLE: a value the dataclass validator rejects in
# ``__post_init__`` (e.g. waves_per_eu=0) raises before supports() is ever called, so
# it belongs in a direct-construction test, not in this grid.
# The qk_lookahead scope on the _spec() base.
_QKLA_SCOPE = dict(
    persistent=True,
    num_persistent=304,
    use_cfvst=True,
    lds_num_buffers=2,
    v_reg_prefetch=True,
    causal_diag_split=True,
    lds_row_pad=0,
)

_CONTRACT_GRID = [
    dict(),
    dict(dtype="fp16"),
    dict(head_size=64),
    dict(causal=False),
    dict(num_query_heads=40, num_kv_heads=8),
    dict(block_n=32),
    dict(block_n=96, seqlen_kv=1536),
    dict(block_n=128),
    dict(block_n=128, head_size=64),
    dict(block_n=512, seqlen_kv=2048),
    dict(persistent=True, num_persistent=228),
    dict(varlen=True),
    dict(seqlen_q=1000, seqlen_kv=1000, ragged=True),  # accepted: on-chip ragged
    dict(seqlen_q=1000, seqlen_kv=1050, ragged=True, causal=False),  # cross-attention
    dict(sliding_window=64),  # accepted: SWA on the default grid
    dict(sliding_window=128, causal=False),  # accepted: left-only band
    # --- band: right_bound (lookahead) ---
    dict(right_bound=64),  # accepted: lookahead
    dict(right_bound=64, sliding_window=128, persistent=True, num_persistent=304),
    dict(
        sliding_window=128, persistent=True, num_persistent=304
    ),  # accepted: SWA persistent
    dict(batch=4),
    dict(batch=64, seqlen_q=16384, seqlen_kv=16384, num_kv_heads=8),
    dict(waves_per_eu=4),
    # --- shared tile geometry: block_m ---
    dict(block_m=_BLOCK_M),  # the default, spelled out
    dict(block_m=128),  # accepted: halves the query tile
    # 1920 keeps this row constructible under the shared spec's exact tiling
    # check; gfx942 support then rejects the 48-row non-wave-aligned geometry.
    dict(block_m=48, seqlen_q=1920, seqlen_kv=1920),
    dict(block_m=1024),  # REJECTED: 2048-thread CTA > the 1024 max
    # --- private: lds_row_pad / v_row_pad (the pad-value sweep surface) ---
    dict(lds_row_pad=0),  # accepted: the unpadded A/B arm
    dict(lds_row_pad=2),  # REJECTED: not a multiple of 4 elements
    dict(v_row_pad=16, use_v_swizzle=False),  # accepted (non-pow2 row: swizzle off)
    dict(v_row_pad=-4),  # REJECTED: negative
    # --- private: use_cfvst (D128 default; pinning ON is legal there, rejected on D64) ---
    dict(dtype="fp16", use_cfvst=False),  # accepted: OFF is always legal
    dict(head_size=64, use_cfvst=True),  # REJECTED: policy says off at D64
    dict(dtype="bf16", head_size=128, use_cfvst=True),  # accepted: policy on at D128
    # --- private: kv_storage_dtype (fp8 KV; the sync-dequant loader replaces the DMA)
    # accepted: D64, where cfvst is off, so V_lds is the natural [token, dim]
    # layout the loader fills. block_m=128 makes block_n*head_size divisible by
    # threads*8.
    dict(head_size=64, block_m=128, kv_storage_dtype="fp8e4m3"),
    # accepted at D128 too, once cfvst is off: the refusal below is about the
    # transposed V layout, not the head size.
    dict(block_m=128, use_cfvst=False, kv_storage_dtype="fp8e4m3"),
    # REJECTED: the D128 base puts cfvst on, and the loader cannot fill a
    # transposed V^T V_lds.
    dict(kv_storage_dtype="fp8e4m3"),
    # REJECTED: attention sinks and the additive bias are the two fp8 refusals
    # that are SCOPE, not an emission limit -- both live in the softmax epilogue
    # and the body emits for either. They are in the grid because that is exactly
    # what makes them easy to drop by accident: nothing downstream would fail.
    dict(head_size=64, block_m=128, kv_storage_dtype="fp8e4m3", use_sinks=True),
    dict(
        head_size=64,
        block_m=128,
        kv_storage_dtype="fp8e4m3",
        use_additive_bias=True,
    ),
    # REJECTED: block_n * head_size is not a multiple of threads * 8, so the
    # sync loader would need a tail guard it does not emit. The accepted fp8
    # rows above all sit on tiles that divide, so without this one the tile
    # predicate has no rejected region here at all.
    dict(head_size=64, block_n=32, block_m=256, kv_storage_dtype="fp8e4m3"),
    # fp8 with persistent / paged / ragged / varlen is NOT in this grid: those
    # four raise in Gfx942AttentionDenseSpec.__post_init__ (as they do on
    # gfx950), so the rows would not be constructible. They are covered by
    # direct construction in
    # test_fp8_refuses_the_unservable_kv_addressing_modes_at_construction.
    # --- private: use_v_swizzle (independent of the pad; cfvst-gated) ---
    dict(dtype="fp16", use_v_swizzle=False),  # accepted: OFF is always legal
    dict(head_size=64, use_v_swizzle=True),  # REJECTED: no V^T path at D64
    # --- private: use_exp2_fast (no rejected region -- see the comment above) ---
    dict(use_exp2_fast=False),
    dict(use_exp2_fast=True),  # accepted: policy is True for every config
    # --- private: iglp (rejected only alongside a PV sched fence) ---
    dict(iglp=False),
    dict(dtype="fp16", iglp=True),
    dict(iglp=True, pv_sched_fence_mask=0),  # REJECTED: iglp owns the schedule
    # --- private: performance-only codegen knobs ---
    # --- private: kv_segments (default grid only) ---
    dict(kv_segments=4),  # accepted
    dict(kv_segments=4, persistent=True, num_persistent=304),  # REJECTED
    # --- private: lds_num_buffers / v_reg_prefetch (persistent BF16 CFVST) ---
    dict(lds_num_buffers=1),  # accepted: the single K buffer
    dict(lds_num_buffers=2),  # REJECTED: default grid
    dict(lds_num_buffers=2, persistent=True, num_persistent=304),  # ACCEPTED: KDB
    dict(v_reg_prefetch=True, persistent=True, num_persistent=304),  # ACCEPTED: VPF
    dict(
        lds_num_buffers=2, v_reg_prefetch=True, persistent=True, num_persistent=304
    ),  # ACCEPTED: both
    dict(v_reg_prefetch=True),  # REJECTED: default grid
    dict(
        use_cfvst=False, lds_num_buffers=2, persistent=True, num_persistent=304
    ),  # REJECTED: needs CFVST
    dict(
        causal_bottom_right=True,
        lds_num_buffers=2,
        persistent=True,
        num_persistent=304,
    ),  # REJECTED: top-left causal only
    dict(dtype="fp16", lds_num_buffers=2),  # REJECTED: pipeline is BF16-only
    dict(iglp=True, iglp_mode=1),  # accepted
    dict(iglp_mode=1),  # REJECTED: needs iglp=True
    dict(pv_loop_order="k_major"),  # accepted
    dict(pv_loop_order="n_major"),  # REJECTED: unknown order
    dict(o_store_width=2),  # accepted (bf16 base)
    dict(o_store_width=3),  # REJECTED: not 1, 2 or 4
    dict(dtype="fp16", o_store_width=2),  # REJECTED: bf16-only below 4
    dict(pv_priority=3),  # accepted
    dict(pv_priority=4),  # REJECTED: s_setprio is 0..3
    dict(pv_sched_fence_mask=0),  # accepted
    dict(pv_sched_fence_mask=0x800),  # REJECTED: past the 11 mask bits
    dict(causal_diag_split=True),  # accepted
    dict(causal=False, causal_diag_split=True),  # REJECTED: causal only
    dict(sliding_window=64, causal_diag_split=True),  # REJECTED: no window
    dict(sliding_window=128, window_wave_skip=True),  # accepted
    dict(window_wave_skip=True),  # REJECTED: needs a sliding window
    # --- private: emit_lse (no rejected region -- see the comment above) ---
    dict(emit_lse=False),
    dict(emit_lse=True, persistent=True, num_persistent=304),
    # --- private: use_additive_bias (both grids; refused where the body cannot honour
    #     it: KV segments, the KDB/VPF pipeline) and use_bias_x4 (bias only) ---
    dict(use_additive_bias=False),
    dict(use_additive_bias=True),  # accepted: default grid
    dict(use_additive_bias=True, persistent=True, num_persistent=304),  # accepted
    dict(use_additive_bias=True, kv_segments=2),  # REJECTED: segment store
    dict(
        use_additive_bias=True,
        lds_num_buffers=2,
        persistent=True,
        num_persistent=304,
    ),  # REJECTED: KDB pipeline
    dict(
        use_additive_bias=True,
        v_reg_prefetch=True,
        persistent=True,
        num_persistent=304,
    ),  # REJECTED: VPF pipeline
    dict(use_additive_bias=True, use_bias_x4=True),  # accepted
    dict(use_additive_bias=True, use_bias_x4=False),  # accepted
    # --- private: qk_lookahead (persistent BF16 D128 KDB + VPF + dsplit) ---
    dict(qk_lookahead=False),  # accepted: the default
    # ACCEPTED on the auto decode: the kernel takes every persistent decode; the
    # xcd_local pairing is dispatch's (test_tuning_space's qk_lookahead pin test).
    dict(qk_lookahead=True, **_QKLA_SCOPE),
    dict(qk_lookahead=True),  # REJECTED: default grid, no KDB / VPF
    dict(qk_lookahead=True, **{**_QKLA_SCOPE, "lds_row_pad": 4}),  # REJECTED: pad
    dict(qk_lookahead=True, **{**_QKLA_SCOPE, "causal_diag_split": False}),  # REJECTED
    dict(qk_lookahead=True, dtype="fp16", **_QKLA_SCOPE),  # REJECTED: bf16 only
    # qk_lookahead with the xcd_local decode (its own check raises at construction).
    dict(
        qk_lookahead=True,
        persist_decode="xcd_local",
        **_QKLA_SCOPE,
        num_query_heads=32,
    ),  # ACCEPTED
    dict(
        qk_lookahead=True,
        persist_decode="xcd_local",
        **_QKLA_SCOPE,
        num_query_heads=32,
        o_store_width=2,
    ),  # REJECTED: o_store_width is not read under qk_lookahead
    # xcd_local without qk_lookahead: a plain persist_decode value.
    dict(persist_decode="xcd_local", **_QKLA_SCOPE, num_query_heads=32),  # ACCEPTED
]


def _grid_id(row) -> str:
    """Value-bearing id: keys alone collide (several block_n / block_m cases)."""
    return "-".join(f"{k}{v}" for k, v in sorted(row.items())) or "base"


def test_contract_grid_exercises_both_sides():
    """Guard against vacuity: if ``supports`` regressed to all-False, the contract
    test below would still pass on every case.

    The thresholds are expressed as a FRACTION of the grid, not as the frozen
    ``>= 6`` this started as: the grid grows every time a field is added, and a fixed
    floor stops being a real vacuity check the moment it is a small fraction of the
    rows. Absolute floors are kept underneath so a shrinking grid cannot weaken the
    guard either.
    """
    verdicts = [
        supports_attention_dense(_spec(**row), arch="gfx942")[0]
        for row in _CONTRACT_GRID
    ]
    accepted = [_grid_id(r) for r, v in zip(_CONTRACT_GRID, verdicts) if v]
    rejected = [_grid_id(r) for r, v in zip(_CONTRACT_GRID, verdicts) if not v]
    floor = max(8, len(_CONTRACT_GRID) // 4)
    assert len(accepted) >= floor, (
        f"grid must exercise the accepted region with >= {floor} of "
        f"{len(_CONTRACT_GRID)} rows, got {len(accepted)}: {accepted}"
    )
    assert len(rejected) >= floor, (
        f"grid must exercise the rejected region with >= {floor} of "
        f"{len(_CONTRACT_GRID)} rows, got {len(rejected)}: {rejected}"
    )


def test_contract_grid_covers_every_tuning_field_on_both_sides():
    """Every gfx942-private spec field must appear in the grid, and -- unless it is
    documented as having no rejected region -- on BOTH sides of the gate.

    Reflection over ``__dataclass_fields__`` again, for the same reason as the
    injectivity table: a knob added to the spec without a supports() gate (or with
    a gate nobody exercised) is exactly the dispatch fall-through hole that function
    exists to close, and a hand-written list of field names would not notice.
    """
    accepted_fields, rejected_fields = set(), set()
    for row in _CONTRACT_GRID:
        ok, _ = supports_attention_dense(_spec(**row), arch="gfx942")
        (accepted_fields if ok else rejected_fields).update(set(row) & _PRIVATE_FIELDS)
    declared = set(_PRIVATE_FIELDS)
    missing = declared - (accepted_fields | rejected_fields)
    assert not missing, (
        f"gfx942-private spec fields absent from _CONTRACT_GRID: {sorted(missing)} -- "
        f"add at least two rows per field (the default and one value that must be "
        f"REJECTED), or document it in _TUNING_FIELDS_WITHOUT_A_REJECTED_REGION"
    )
    assert declared - accepted_fields == set(), (
        f"no ACCEPTED grid row for {sorted(declared - accepted_fields)}: the "
        f"supports => build contract is never exercised for those knobs"
    )
    unexercised = declared - rejected_fields - _TUNING_FIELDS_WITHOUT_A_REJECTED_REGION
    assert not unexercised, (
        f"no REJECTED grid row for {sorted(unexercised)}: either add a value that "
        f"supports_attention_dense must reject, or -- if the field genuinely has no "
        f"illegal value -- record it in _TUNING_FIELDS_WITHOUT_A_REJECTED_REGION with "
        f"the reason"
    )
    strays = _TUNING_FIELDS_WITHOUT_A_REJECTED_REGION & rejected_fields
    assert not strays, (
        f"{sorted(strays)} are declared to have no rejected region but a grid row "
        f"was rejected -- they are gated now; drop them from that set"
    )


@pytest.mark.parametrize("row", _CONTRACT_GRID, ids=_grid_id)
def test_supports_true_implies_build_succeeds(row):
    """The load-bearing invariant. If ``supports`` says yes, ``build`` must not
    raise; if it says no, ``build`` must raise rather than emit a kernel.

    Exercised over the gfx942-private knobs as well as the shared ones: ``supports``
    validates the whole spec, so a knob that only the BUILDER rejects reopens the
    dispatch fall-through hole this contract closes."""
    spec = _spec(**row)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    if ok:
        kd = build_attention_dense(spec, arch="gfx942")
        assert kd is not None
        # ...and the emitted symbol must be the name the launcher cache will key on
        # for this spec -- otherwise the sweep point compiles under one identity and
        # is looked up under another.
        assert kd.name == gfx942_kernel_name(spec)
    else:
        with pytest.raises(ValueError, match="unsupported"):
            build_attention_dense(spec, arch="gfx942")
        assert why


# --------------------------------------------------------------------------- #
# launch geometry
# --------------------------------------------------------------------------- #
def test_grid_and_block_geometry():
    s = _spec(seqlen_q=2048, num_query_heads=128, batch=1, nonpersist_decode="qb_minor")
    assert attention_dense_grid(s) == (2048 // _BLOCK_M, 128, 1)
    assert attention_dense_block(s) == (s.num_waves * 64, 1, 1)
    assert attention_dense_block(s) == (_EXPECTED_WORKGROUP_SIZE, 1, 1)


def test_grid_covers_every_query_row_and_head():
    for sq, hq, batch in ((2048, 128, 1), (512, 16, 4), (4096, 40, 2)):
        s = _spec(
            seqlen_q=sq,
            seqlen_kv=sq,
            num_query_heads=hq,
            num_kv_heads=8,
            batch=batch,
            nonpersist_decode="qb_minor",
        )
        nqb, ghq, gb = attention_dense_grid(s)
        assert nqb * _BLOCK_M == sq, "grid must tile an aligned seqlen_q exactly"
        assert (ghq, gb) == (hq, batch)


def test_persistent_grid_geometry_and_build():
    """P4: ``attention_dense_grid`` is the 1-D ``num_persistent`` grid, and the
    persistent body now BUILDS (was rejected as P4 in P0-P3). Keep those in sync."""
    sp = _spec(persistent=True, num_persistent=228)
    assert attention_dense_grid(sp) == (228, 1, 1)
    ok, _ = supports_attention_dense(sp, arch="gfx942")
    assert ok
    assert build_attention_dense(sp, arch="gfx942") is not None


def test_extents_just_under_the_32_bit_limit_are_accepted():
    """Paired with the rejections above: without this, tightening _INT32_LIMIT to
    any smaller value would go unnoticed. 16128 = 63*256 keeps the tile multiples
    legal; kv=2113929216 B and qo=1056964608 elems are both < 2**31."""
    ok, why = supports_attention_dense(
        _spec(
            batch=64,
            seqlen_q=16128,
            seqlen_kv=16128,
            num_query_heads=8,
            num_kv_heads=8,
        ),
        arch="gfx942",
    )
    assert ok, why


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_ragged_byte_extent_past_32_bit_voffset_is_rejected(arch):
    """The ragged bodies address Q/O with an i32 *byte* voffset (``addr * 2``,
    ``mul nsw``), so qo_elems in [2**30, 2**31) passes the element bound but
    overflows. B8 S8200 Hq128 D128: qo = 1_074_790_400 elems, 2_149_580_800 B."""
    from kernels.gfx950.attention_dense import Gfx950AttentionDenseSpec
    from kernels.gfx950.attention_dense import (
        supports_attention_dense as supports_gfx950,
    )

    if arch == "gfx942":
        supports, AttentionDenseSpec = (
            supports_attention_dense,
            Gfx942AttentionDenseSpec,
        )
    else:
        supports, AttentionDenseSpec = supports_gfx950, Gfx950AttentionDenseSpec
    shape = dict(
        batch=8,
        seqlen_q=8200,
        seqlen_kv=8200,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
    )
    ok, why = supports(AttentionDenseSpec(**shape, ragged=True), arch=arch)
    assert not ok
    assert "Q/O extent is" in why and "buffer-resource limit" in why
    # The aligned path indexes Q/O by element, so the same element count is fine.
    aligned = dict(shape, seqlen_q=8192, seqlen_kv=8192)
    ok, why = supports(AttentionDenseSpec(**aligned), arch=arch)
    assert ok, why


@pytest.mark.parametrize(
    "kw,marker",
    [
        (dict(batch=0), "batch"),
        (dict(batch=-1), "batch"),
        (dict(seqlen_q=-256, seqlen_kv=-256), "seqlen"),
        (dict(num_query_heads=0, num_kv_heads=8), "num_query_heads"),
        (dict(num_query_heads=8, num_kv_heads=-1), "num_kv_heads"),
    ],
)
def test_supports_rejects_non_positive_extents(kw, marker):
    """Every dataclass validator is a divisibility test and Python's `%` is
    sign-following (-256 % 256 == 0, 8 % -1 == 0), so zero/negative shapes pass all
    of them. num_query_heads=0 is the worst: gqa == 0 emits `sdiv i32 %hq, 0`."""
    ok, why = supports_attention_dense(_spec(**kw), arch="gfx942")
    assert not ok, f"{kw} must be rejected (supports said ok)"
    assert marker in why, why


def test_supports_returns_rather_than_raises_for_block_n_zero():
    """__post_init__ evaluates `seqlen_kv % block_n` before validating block_n > 0,
    so block_n=0 raises ZeroDivisionError -- which must not escape a (bool, str) API.

    Built as the gfx942 subclass, not the base, on purpose: ``supports`` promotes a
    base spec via ``_as_gfx942_spec``, which reconstructs it and therefore re-runs
    ``__post_init__``. That re-run is a no-op for any spec that legitimately exists
    (it already passed the same validator once), so the only thing it would catch
    here is this test's own ``object.__setattr__`` smuggling -- masking the
    defensive gate further down in ``supports`` that this test exists to pin.
    Constructing the subclass makes the promotion an isinstance short-circuit and
    keeps the smuggled value reaching the gate.
    """
    base = Gfx942AttentionDenseSpec(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=128,
        num_kv_heads=8,
        head_size=128,
        causal=True,
        dtype="bf16",
        block_n=64,
    )
    object.__setattr__(base, "block_n", 0)  # frozen dataclass; bypass the ctor
    ok, why = supports_attention_dense(base, arch="gfx942")
    assert not ok and why


def test_tile_end_barrier_drains_lds_before_the_barrier():
    """C1 regression guard, both V-feed paths.

    NBUF=1: the next iteration refills the SAME K/V LDS buffer, so the tile-END
    rendezvous must drain lgkmcnt BEFORE s_barrier. A bare s_barrier is NOT enough on
    gfx942 -- FeatureBackOffBarrier makes SIInsertWaitcnts skip the conservative
    pre-barrier drain, so the do_pv ds_reads stay in flight across it and another
    wave overwrites V_lds underneath them. Tested for BOTH:
      * naive V (D64 / bf16): V lands via async DMA, so the tile-START barrier can be
        bare + vmcnt(0) (making the DMA writes visible; draining lgkm would be dead);
      * conflict-free V / cfvst (D128 fp16, P1): V is published by an in-loop
        ds_write, so the tile-START rendezvous ALSO must be sync_lds_only -- a bare
        barrier there would race the perm_b32 store the same way the tile-end raced.
    """
    for spec, cfvst in (
        (_spec(head_size=64, dtype="fp16"), False),
        (_spec(head_size=128, dtype="fp16"), True),
    ):
        kernel = build_attention_dense(spec, arch="gfx942")
        loops = [o for o in kernel.body.ops if o.name == "scf.for"]
        assert len(loops) == 1, "expected exactly one KV loop"
        loop = loops[0]
        body = [o.name for o in loop.regions[0].ops]
        assert body[-1] == "scf.yield"
        assert body[-2] == "tile.sync_lds_only", (
            "tile-end rendezvous must be sync_lds_only (s_waitcnt lgkmcnt(0) + "
            f"s_barrier), not {body[-2]!r} -- a bare s_barrier races V_lds"
        )
        if cfvst:
            # cfvst tile-START: V is an in-loop ds_write, so publication is
            # sync_lds_only (lgkm drain + barrier), NOT a bare s_barrier, and it
            # follows a vmcnt(0) that drained the K DMA + V register loads.
            assert "tile.s_barrier_bare" not in body, (
                "cfvst tile-start must NOT use a bare s_barrier -- the V perm_b32 "
                "store needs an lgkm drain before publication (sync_lds_only)"
            )
            # >= 2 sync_lds_only: the store-publication one and the tile-end one.
            assert body.count("tile.sync_lds_only") >= 2
            assert "tile.s_waitcnt" in body
        else:
            # naive tile-START stays bare + vmcnt(0).
            i = body.index("tile.s_barrier_bare")
            assert body[i - 1] == "tile.s_waitcnt"
        # And the tile-end barrier must not be elidable: the elide pass targets
        # body_ops[-2].
        assert loop.attrs["elide_trailing_barrier"] is False


@pytest.mark.parametrize("head_size", (64, 128))
def test_fp8_tile_start_barrier_drains_lds_before_the_barrier(head_size):
    """The fp8 KV body's tile-START rendezvous, the third V-feed path.

    fp8 keeps the naive [token, dim] V layout, but it does NOT ride the async
    DMA: ``_sync_fp8_load`` publishes both K_lds and V_lds with in-loop
    ``ds_write``s. So the naive path's bare ``s_barrier`` + ``vmcnt(0)`` is
    wrong here for the cfvst reason -- without an lgkm drain ahead of the
    barrier, FeatureBackOffBarrier lets LLVM sink the wait past it to the
    ds_read consumer and the next wave reads K_lds/V_lds mid-write.

    The loader emits the drain itself (as its last op) rather than switching
    the caller to ``sync_lds_only``, so this asserts the emitted ORDER:
    lgkmcnt(0), then vmcnt(0), then the barrier, with nothing in between.
    Deleting that wait leaves every other gfx942 dense suite green.
    """
    # use_cfvst is explicit because policy turns it on at D128, which fp8
    # refuses; the dispatch factory pins it off the same way.
    spec = _spec(
        head_size=head_size,
        dtype="bf16",
        kv_storage_dtype="fp8e4m3",
        use_cfvst=False,
    )
    kernel = build_attention_dense(spec, arch="gfx942")
    loops = [o for o in kernel.body.ops if o.name == "scf.for"]
    assert len(loops) == 1, "expected exactly one KV loop"
    ops = list(loops[0].regions[0].ops)
    bar = [i for i, o in enumerate(ops) if o.name == "tile.s_barrier_bare"]
    assert len(bar) == 1, f"expected one tile-start barrier, got {len(bar)}"
    i = bar[0]
    assert [o.name for o in ops[i - 2 : i]] == ["tile.s_waitcnt", "tile.s_waitcnt"], (
        "the fp8 tile-start barrier must be preceded by two waits, not "
        f"{[o.name for o in ops[i - 2 : i]]!r}"
    )
    assert ops[i - 2].attrs["lgkmcnt"] == 0, (
        "LOAD-BEARING: the sync-dequant loader's ds_writes need an lgkm drain "
        "immediately before the barrier, ahead of the vmcnt wait"
    )
    assert ops[i - 1].attrs["vmcnt"] == 0
    # The ds_writes it drains are the last thing before it.
    assert ops[i - 3].name == "tile.smem_store_vN"
    # The tile-end rendezvous keeps the NBUF=1 guarantee the bf16 arms pin.
    body = [o.name for o in ops]
    assert body[-2:] == ["tile.sync_lds_only", "scf.yield"]
    assert loops[0].attrs["elide_trailing_barrier"] is False


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("persistent", dict(persistent=True, num_persistent=304)),
        ("paged", dict(paged=True, block_size=16, num_kv_blocks=512)),
        ("ragged", dict(ragged=True)),
        ("varlen", dict(varlen=True)),
    ],
)
def test_fp8_refuses_the_unservable_kv_addressing_modes_at_construction(mode, extra):
    """fp8 + persistent / paged / ragged / varlen cannot be CONSTRUCTED on gfx942.

    These four are the fp8 refusals that no other field can fix: each names a
    KV-addressing mode (indirected, partial, or grid-rescheduled tiles) the
    sync-dequant loader does not implement. gfx950 has refused them in
    ``__post_init__`` since its own fp8 landed, and gfx942 refusing them only in
    ``supports_attention_dense`` left a gfx942-only state where a hand-built
    spec -- a sweep row, a rehydrated descriptor, a test -- exists, names itself
    with the fp8 token, and no builder serves it.

    They are therefore NOT in ``_CONTRACT_GRID``, which requires constructible
    rows. The rest of what fp8 refuses stays in ``supports()`` and is in the
    grid; see the fp8 block there.
    """
    kwargs = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=64,
        causal=True,
        dtype="bf16",
        block_m=128,
        kv_storage_dtype="fp8e4m3",
        **extra,
    )
    # The same spec without the fp8 cache is legal, so the refusal is about the
    # combination and not about the mode or this shape.
    Gfx942AttentionDenseSpec(**{**kwargs, "kv_storage_dtype": None})
    with pytest.raises(ValueError, match="fp8 KV is not yet supported"):
        Gfx942AttentionDenseSpec(**kwargs)


# --------------------------------------------------------------------------- #
# P2 exp2_fast policy + fused rescale
# --------------------------------------------------------------------------- #
def _walk_op_names(op):
    """Yield every op name in the op tree (op + all nested region ops)."""
    yield op.name
    for region in getattr(op, "regions", ()):
        for child in region.ops:
            yield from _walk_op_names(child)


@pytest.mark.parametrize(
    "head_size, dtype, persistent, expected",
    [
        # fp16 D128 is byte-identical across the exp2_fast boundary and unaffected on
        # either grid in the sweeps -> stays enabled everywhere.
        (128, "fp16", False, True),
        (128, "fp16", True, True),
        (64, "fp16", False, True),
        (64, "fp16", True, True),
        # bf16 D64: enabled (fused rescale gave the P2 headroom; no D128 grid cost).
        (64, "bf16", False, True),
        (64, "bf16", True, True),
        # bf16 D128 DEFAULT-GRID GUARD: plain exp2 on the default grid, exp2_fast on
        # the persistent grid. The predicate reads no shape -- see
        # default_use_exp2_fast.
        (128, "bf16", False, False),
        (128, "bf16", True, True),
    ],
)
def test_exp2_fast_policy_bf16_d128_default_grid_guard(
    head_size, dtype, persistent, expected
):
    """exp2_fast is enabled for every config EXCEPT bf16 head_dim=128 on the default
    grid, which reverts to plain exp2. It is numerically safe everywhere (both softmax
    args -- alpha's m_i - m_new and p's s - m_new -- are <= 0, exactly exp2_fast's
    precondition), so this is a pure perf gate. bf16 D128 on the default grid is
    occupancy/latency-bound, where exp2_fast's register/schedule shift never pays;
    the persistent grid keeps the softmax VALU on the critical path, so it wins there
    uniformly. fp16 D128 -- byte-identical across the boundary -- is unaffected on
    either grid. The predicate reads only compile-time config, never the problem shape,
    which is what lets bf16 D128 share one runtime-shape binary. Pins the guard so a
    future edit that changes the enabled set has to update this matrix on purpose.
    """
    assert default_use_exp2_fast(head_size, dtype, persistent) is expected


@pytest.mark.parametrize(
    "head_size, dtype, block_n, expected",
    [
        # cfvst path (D128, both dtypes): pad is DERIVED so V_LDROW = block_n + pad is
        # the smallest pow2 >= max(64, block_n) -> the XOR swizzle engages at EVERY
        # tile width, not only block_n=64.
        (128, "fp16", 64, 0),  # shipped tile; V_LDROW=64 (golden pinned here)
        (128, "fp16", 32, 32),  # small-tile double-K variant; V_LDROW=64, swizzle ON
        (128, "fp16", 128, 0),  # wide tile; V_LDROW=128, swizzle ON
        (128, "bf16", 64, 0),  # bf16 D128 takes the same transposed-V path
        (128, "bf16", 32, 32),
        (64, "fp16", 64, 8),  # D64 naive-V layout -> no swizzle
        (64, "bf16", 64, 8),
    ],
)
def test_v_row_pad_policy_matches_the_cfvst_swizzle_matrix(
    head_size, dtype, block_n, expected
):
    """On the cfvst path (D128) v_row_pad is DERIVED from block_n so V_lds is the
    smallest pow2 >= max(64, block_n) wide and the XOR bank-conflict swizzle engages at
    any tile width; 8 (no swizzle) everywhere else. This
    pins the derived values so a future edit that flips one arm updates this on purpose.
    """
    assert _v_row_pad(head_size, dtype, block_n, False) == expected


@pytest.mark.parametrize("block_n", [32, 64, 128])
def test_cfvst_swizzle_engages_at_every_block_n(block_n):
    """Regression guard for the tile-width axis: on the cfvst path the derived pad keeps
    V_LDROW = block_n + pad a pow2 >= 64 at EVERY block_n, so the swizzle never silently
    turns off (a constant pad dropped it + wasted LDS at block_n != 64). The non-cfvst
    path stays unpadded (no swizzle)."""
    for dtype in ("fp16", "bf16"):
        v_ldrow = block_n + _v_row_pad(128, dtype, block_n, False)
        assert v_ldrow == _v_swizzle_width(block_n), (dtype, block_n, v_ldrow)
        assert v_ldrow >= 64 and (v_ldrow & (v_ldrow - 1)) == 0, (block_n, v_ldrow)
    assert _v_row_pad(64, "bf16", block_n, False) == 8


@pytest.mark.parametrize("block_n", [64, 32])
def test_cfvst_swizzle_is_emitted_in_ir_with_matching_store_read_mask(block_n):
    """The V^T swizzle must appear in the lowered IR with the SAME mask on the store
    and the read. A store/read mask mismatch is the silent-wrong-answer bug for this
    pattern, and the fp32-oracle numeric test cannot catch it -- store and read apply
    the same permutation regardless, so an off build is numerically identical. Pure
    text lowering, CPU lane (no comgr / no GPU).

    The swizzle key ``(dim & (V_LDROW//4 - 1)) << 2`` lowers to an ``and i32`` / ``shl
    i32 .., 2`` / ``xor i32`` triple, and the ONLY ``and i32 x, C`` mask in this kernel
    is that swizzle mask -- so the set of such constants must be exactly the derived
    ``V_LDROW//4 - 1`` (two distinct values == store and read drifted). Forcing
    ``use_v_swizzle=False`` drops the swizzle, so the mask disappears and 'on' is
    provably distinct from 'off'."""
    import re

    spec = _spec(head_size=128, dtype="fp16", block_n=block_n)
    expected_mask = (block_n + _v_row_pad(128, "fp16", block_n, False)) // 4 - 1

    def _swz_masks(ir):
        consts = {int(c) for c in re.findall(r"\band i32 [^,]+, (\d+)", ir)}
        return sorted(consts & {7, 15, 31, 63})

    def _xors(ir):
        return len(re.findall(r"\bxor i32\b", ir))

    on = _lower(build_attention_dense(spec, arch="gfx942"))
    assert _swz_masks(on) == [expected_mask], (block_n, _swz_masks(on))
    assert _xors(on) > 2, ("swizzle triple absent", block_n, _xors(on))

    off = _lower(
        build_attention_dense(
            dataclasses.replace(spec, use_v_swizzle=False), arch="gfx942"
        )
    )
    assert _swz_masks(off) == [], (block_n, _swz_masks(off))
    assert _xors(off) < _xors(on)


def test_default_v_row_pad_resolves_through_policy():
    """The shipped default leaves ``v_row_pad=None`` and resolves through the policy,
    derived from (head_size, dtype, block_n): D128 -> a pow2 (>=64) V_LDROW at any
    width (swizzle on), 8 otherwise; an explicit override still wins. Guards that
    production picks up the swizzle without a hand-set pad, at block_n 64 AND 32."""
    fp16_d128 = _spec(head_size=128, dtype="fp16")  # block_n=64 default
    fp16_d128_bn32 = _spec(head_size=128, dtype="fp16", block_n=32)
    bf16_d128 = _spec(head_size=128, dtype="bf16")
    bf16_d64 = _spec(head_size=64, dtype="bf16")
    # Tri-state: the shipped default is None ("resolve through the policy"), so a
    # harness that omits the field tracks whatever ships instead of freezing a value.
    assert Gfx942AttentionDenseSpec.__dataclass_fields__["v_row_pad"].default is None
    assert fp16_d128.v_row_pad is None
    assert fp16_d128.resolved_v_row_pad() == 0  # V_LDROW=64, swizzle on
    assert fp16_d128_bn32.resolved_v_row_pad() == 32  # V_LDROW=64 too
    assert bf16_d128.resolved_v_row_pad() == 0  # same transposed-V path as fp16
    assert bf16_d64.resolved_v_row_pad() == 8
    assert dataclasses.replace(fp16_d128, v_row_pad=16).resolved_v_row_pad() == 16


@pytest.mark.parametrize(
    "head_size, dtype",
    [(128, "fp16"), (64, "fp16"), (64, "bf16"), (128, "bf16")],
)
@pytest.mark.parametrize("use_exp2_fast", [False, True])
def test_softmax_emits_the_gated_exp2_intrinsic(head_size, dtype, use_exp2_fast):
    """The resolved exp2_fast decision actually selects the intrinsic in the IR.

    exp2_fast lowers to ``math.exp2_fast`` (llvm.amdgcn.exp2.f32 -> one v_exp_f32);
    plain exp2 lowers to ``math.exp2`` (llvm.exp2.f32, guarded range reduction). The
    softmax path must emit exactly one family, matching the resolved value. This is
    parametrized on the spec field rather than the policy: the policy is now True for
    every config, so branching on it would make the plain-exp2 arm dead and leave
    ``b.exp2`` untested -- yet ``use_exp2_fast=False`` is still an accepted, swept
    override. Forcing both values keeps both codegen arms pinned. Each config is
    isolated, so a failure is reported even if an earlier one regresses.
    """
    spec = _spec(head_size=head_size, dtype=dtype, use_exp2_fast=use_exp2_fast)
    kernel = build_attention_dense(spec, arch="gfx942")
    names = [n for op in kernel.body.ops for n in _walk_op_names(op)]
    has_fast = "math.exp2_fast" in names
    has_plain = "math.exp2" in names
    if spec.resolved_use_exp2_fast():
        assert has_fast and not has_plain, (
            f"{dtype} D{head_size}: tuning says exp2_fast but IR has "
            f"fast={has_fast} plain={has_plain}"
        )
    else:
        assert has_plain and not has_fast, (
            f"{dtype} D{head_size}: tuning says plain exp2 but IR has "
            f"fast={has_fast} plain={has_plain}"
        )


@pytest.mark.parametrize(
    "head_size, dtype", [(128, "fp16"), (64, "fp16"), (64, "bf16"), (128, "bf16")]
)
def test_fused_rescale_casts_each_p_exactly_once(head_size, dtype):
    """P2 fused rescale: exp2 -> l_local accumulate -> cast -> pack in one pass.

    The pre-P2 code built a full f32 ``p_vals`` matrix (N_SUB*16 values), reduced it
    into ``l_local``, THEN cast+packed it in a separate ``relayout_p`` pass -- holding
    all those f32 regs live across both. The fused rescale casts each P exp result to
    ``dtype`` inline instead, so in the loop there is exactly ONE ``arith.cast_f32_to``
    per P element and the exp count is that plus one (alpha). More casts than P
    elements would mean a second materialization pass (the live-range regression this
    change removed) survived. The P-element count is ``N_SUB*16 = (block_n//32)*16``,
    which is head-size-independent, so it is derived from the spec here rather than
    hardcoded -- the assertion stays honest if block_n ever changes. Covers both the
    cfvst path (D128 fp16) and the naive-V path (D64, bf16) so neither can regress.

    NOTE: this pins the cast/exp COUNTS, not the ``l_local`` accumulation ORDER. The
    bit-identical-order claim is a numeric property verified by the GPU cohort (this
    file is not a numeric lane -- see the module docstring), not by op counting.
    """
    spec = _spec(head_size=head_size, dtype=dtype)
    n_p = spec.block_n // 32 * 16  # N_SUB * 16 -- P elements the softmax exps produce
    kernel = build_attention_dense(spec, arch="gfx942")
    loops = [o for o in kernel.body.ops if o.name == "scf.for"]
    assert len(loops) == 1
    names = list(_walk_op_names(loops[0]))
    n_exp = names.count("math.exp2_fast") + names.count("math.exp2")
    n_cast = names.count("arith.cast_f32_to")
    if dtype == "bf16" and spec.resolved_use_cfvst():
        # bf16 on the transposed-V path packs P with one perm_b32 per element pair
        # (_pack_p_bf16) instead of a generic cast per element; the V^T store adds
        # two perms per 2x2 block it owns.
        threads = spec.block_m // 32 * 64
        v_items = (spec.block_n // 2) * (head_size // 2) // threads
        assert n_cast == 0, n_cast
        assert names.count("tile.perm_b32") == n_p // 2 + 2 * v_items
        n_cast = n_p
    # exactly one P cast per P element -- no second pass (o_acc rescale uses
    # fmul/vec_pack, not cast; the final output cast lives outside the loop).
    assert n_cast == n_p, (
        f"{dtype} D{head_size}: expected {n_p} P casts (one per element, fused), "
        f"got {n_cast} -- a standalone relayout/materialization pass may have survived"
    )
    # one exp per P element plus alpha's exp.
    assert (
        n_exp == n_p + 1
    ), f"{dtype} D{head_size}: expected {n_p + 1} exps (P + alpha), got {n_exp}"


# --------------------------------------------------------------------------- #
# P3 waves-per-eu occupancy tune
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "head_size, dtype, expected",
    [
        (64, "bf16", 4),  # 2 WG/CU (215->117 VGPR, 0 spill) -- +~50% at long seq
        (64, "fp16", 2),  # wpe=3 reaches 2 WG/CU but loses more ILP than it buys
        (128, "fp16", 2),  # LDS-bound at ~33-34 KB: no wpe reaches a 2nd WG/CU
        (128, "bf16", 2),  # LDS-bound: same
    ],
)
def test_waves_per_eu_selector_matches_measured_matrix(head_size, dtype, expected):
    """The per-config waves-per-eu is a measured occupancy fact, not a preference.

    Only bf16 D64 is overridden (to 4); every other config keeps the default 2. This
    pins the exact matrix so a future edit that flips one arm must update it on purpose
    (see :func:`_tuned_waves_per_eu` for the per-config measurement rationale).
    """
    assert _tuned_waves_per_eu(head_size, dtype) == expected


def test_build_bakes_the_tuned_waves_per_eu_attribute():
    """The tuned value reaches the emitted ``amdgpu-waves-per-eu`` kernel attribute.

    waves_per_eu changes register allocation and is baked into both the kernel_name
    (``wpe{N}``) and the attribute, so a spec built at waves_per_eu=4 must emit the 4
    attribute -- otherwise the name and the binary disagree (the cache-collision class
    of bug guarded elsewhere by :func:`gfx942_kernel_name`).
    """
    spec = _spec(head_size=64, dtype="bf16", waves_per_eu=4)
    kernel = build_attention_dense(spec, arch="gfx942")
    assert kernel.attrs.get("waves_per_eu") == 4
    # Anchored on the full suffix, not a bare "_wpe4" (which "_wpe14" would also
    # match). Both grids are on the runtime-shape path, so neither carries a batch
    # token: batch is a kernel param, sizes nothing baked, and keeping it in the
    # symbol would give two specs sharing ONE cache key two different names. The
    # persistent arm is asserted separately so the suffix check covers the grid
    # whose name carries extra (persist/decode) tokens ahead of it.
    for grid in (spec, dataclasses.replace(spec, persistent=True, num_persistent=64)):
        assert grid.runtime_shape
        assert build_attention_dense(grid, arch="gfx942").attrs["waves_per_eu"] == 4
        assert gfx942_kernel_name(grid).endswith("_gfx942_wpe4")
        assert not re.search(r"_b\d+", gfx942_kernel_name(grid))


def test_dispatch_applies_gfx942_waves_per_eu_and_leaves_gfx950_alone():
    """The gfx942 dispatch spec factory applies the tune; gfx950 stays at the default.

    The tune lives in gfx942's OWN ``tuned_base_spec`` (``dispatch/attention/gfx942_dense.py``),
    so the kernel_name ``wpe`` tag and the emitted attribute agree on the dispatched
    path (``attention_tuning_spec`` -> ``run_attention_dense_torch``). gfx950 has a
    separate factory in its own arch module which MUST keep the spec default
    (waves_per_eu=2) -- this is the do-not-touch-gfx950 guard as an executable
    assertion. Both are exercised here precisely because they are now two functions:
    the guard is that they stayed different in the intended direction only.
    """
    from dispatch.attention import (
        AttentionRequest,
        attention_tuning_spec,
        tuning_spec_with_knobs,
    )

    def _dense_spec(req, **knobs):
        if knobs:
            return tuning_spec_with_knobs(req, "gfx942_dense", knobs).kernel_spec
        return attention_tuning_spec(req, "gfx942_dense").kernel_spec

    def _dense_spec_gfx950(req):
        return attention_tuning_spec(req, "gfx950_dense_grid").kernel_spec

    # The gfx942 tune is an OVERRIDE relative to the shared spec's default; if that
    # default (owned by the gfx950 file) ever shifts, the "== 2" baseline below would
    # be silently wrong. Pin it so the assumption is explicit and fails loudly.
    assert (
        AttentionDenseSpec(
            batch=1,
            seqlen_q=2048,
            seqlen_kv=2048,
            num_query_heads=16,
            num_kv_heads=4,
            head_size=64,
            dtype="bf16",
            causal=True,
            block_n=64,
        ).waves_per_eu
        == 2
    )

    def _req(dtype, d, arch):
        return AttentionRequest(
            batch=1,
            nhead_q=16,
            nhead_k=4,
            seqlen_q=2048,
            seqlen_k=2048,
            hdim_q=d,
            hdim_v=d,
            arch=arch,
            mask_type=1,
            dtype=dtype,
        )

    # gfx942: only bf16 D64 is bumped to 4.
    assert _dense_spec(_req("bf16", 64, "gfx942")).waves_per_eu == 4
    assert _dense_spec(_req("fp16", 64, "gfx942")).waves_per_eu == 2
    assert _dense_spec(_req("bf16", 128, "gfx942")).waves_per_eu == 2
    assert _dense_spec(_req("fp16", 128, "gfx942")).waves_per_eu == 2
    # gfx950: untouched, spec default preserved even for the bf16-D64 shape.
    assert _dense_spec_gfx950(_req("bf16", 64, "gfx950")).waves_per_eu == 2

    # End-to-end: the dispatched (tuned) spec's wpe actually reaches the emitted
    # attribute -- not just the spec field. Guards against a builder that ignores
    # spec.waves_per_eu (which would keep the name/binary from agreeing).
    tuned = _dense_spec(_req("bf16", 64, "gfx942"))
    kernel = build_attention_dense(tuned, arch="gfx942")
    assert kernel.attrs.get("waves_per_eu") == 4
    # The K row-group pad needs no gfx942 tag: the SHARED name already carries
    # kpad{N} for it, so the gfx942 suffix ends at the waves-per-eu bump.
    assert gfx942_kernel_name(tuned).endswith("_wpe4")
    assert "_kpad8_" in gfx942_kernel_name(tuned)


# --------------------------------------------------------------------------- #
# P3 D64 K-LDS bank-conflict pad (Hypothesis #3) wiring
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("head_size, expected", [(64, True), (128, False)])
def test_k_group_pad_active_only_on_the_packed_path(head_size, expected):
    """The pad applies on the PACKED path only (rows_per_instr > 1, i.e. D64 here).
    D128 packs one row per DMA instruction and already carries a per-row K pad, so
    re-padding it would double-count. Same gate gfx950 spells `128 // head_size > 1`."""
    assert _k_group_pad_active(_spec(head_size=head_size)) is expected


def test_k_group_stride_matches_the_gfx950_formula():
    """One lever, one formula. gfx950's builder computes
    ``LDROW = K_GROUP * D + spec.lds_k_group_pad``; gfx942 must agree exactly, or the
    two arches have silently forked a shared spec field."""
    for d, rpi in ((64, 2), (128, 1)):
        spec = _spec(head_size=d)
        assert _k_group_stride(spec) == rpi * d + spec.lds_k_group_pad
    # the shipped D64 value, spelled out so a default change is loud
    assert _k_group_stride(_spec(head_size=64)) == 136  # 2*64 + 8


def test_k_group_pad_zero_reproduces_the_unpadded_layout():
    """``lds_k_group_pad=0`` IS the A/B probe -- it is what prices the pad's ~2x, and
    it replaced the old gfx942-private module override. It must disable the padded
    layout and name itself distinguishably, or an A/B run silently compares a kernel
    against itself through a name-keyed cache."""
    on = _spec(head_size=64, dtype="fp16")
    off = dataclasses.replace(on, lds_k_group_pad=0)
    assert _k_group_pad_active(on) is True
    assert _k_group_pad_active(off) is False
    assert gfx942_kernel_name(on) != gfx942_kernel_name(off)
    assert "_kpad8_" in gfx942_kernel_name(on)
    assert "_kpad0_" in gfx942_kernel_name(off)
    for spec in (on, off):
        built = build_attention_dense(spec, arch="gfx942")
        assert built.name == gfx942_kernel_name(spec)


def test_k_group_pad_is_inert_at_d128():
    """D128 must ignore the field entirely -- no layout change, no name change --
    since its K pad is per-row via _lds_row_stride."""
    d128 = _spec(head_size=128, dtype="fp16")
    for pad in (0, 8, 24):
        alt = dataclasses.replace(d128, lds_k_group_pad=pad)
        assert _k_group_pad_active(alt) is False
        assert gfx942_kernel_name(alt) == gfx942_kernel_name(d128)


def test_dispatch_ships_the_padded_d64_path_without_restating_the_pad():
    """The gfx942 dispatch spec must SHIP the pad at D64 -- but by inheriting the
    shared default, not by restating it. Restating would recreate the per-arch
    duplicate that collapsing ``d64_kpad`` into ``lds_k_group_pad`` removed, and would
    let the two drift. gfx950's own factory is exercised alongside to pin that this
    branch changed nothing for it."""
    from dispatch.attention import (
        AttentionRequest,
        attention_tuning_spec,
        tuning_spec_with_knobs,
    )

    def _dense_spec(req, **knobs):
        if knobs:
            return tuning_spec_with_knobs(req, "gfx942_dense", knobs).kernel_spec
        return attention_tuning_spec(req, "gfx942_dense").kernel_spec

    def _dense_spec_gfx950(req):
        return attention_tuning_spec(req, "gfx950_dense_grid").kernel_spec

    # Pin the shared default: every assertion below is relative to it, so a silent
    # upstream change to the pad amount must fail loudly here rather than downstream.
    assert (
        AttentionDenseSpec(
            batch=1,
            seqlen_q=2048,
            seqlen_kv=2048,
            num_query_heads=16,
            num_kv_heads=4,
            head_size=64,
            dtype="fp16",
            causal=True,
            block_n=64,
        ).lds_k_group_pad
        == 8
    )

    def _req(dtype, d, arch):
        return AttentionRequest(
            batch=1,
            nhead_q=16,
            nhead_k=4,
            seqlen_q=2048,
            seqlen_k=2048,
            hdim_q=d,
            hdim_v=d,
            arch=arch,
            mask_type=1,
            dtype=dtype,
        )

    # D64 ships padded on both dtypes; D128 is inert.
    for dtype in ("fp16", "bf16"):
        assert _k_group_pad_active(_dense_spec(_req(dtype, 64, "gfx942"))) is True
        assert _k_group_pad_active(_dense_spec(_req(dtype, 128, "gfx942"))) is False
    # gfx950's factory also leaves the field at the shared default -- neither arm
    # restates it, which is the point of unifying them.
    assert _dense_spec_gfx950(_req("fp16", 64, "gfx950")).lds_k_group_pad == 8

    # End-to-end: the dispatched D64 spec's pad reaches the emitted symbol + layout.
    tuned = _dense_spec(_req("fp16", 64, "gfx942"))
    kernel = build_attention_dense(tuned, arch="gfx942")
    assert kernel.name == gfx942_kernel_name(tuned)
    assert "_kpad8_" in kernel.name
    assert _k_group_stride(tuned) == 136


# --------------------------------------------------------------------------- #
# Gfx942AttentionDenseSpec.iglp -- the never-before-executed codegen branch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype, d", [("fp16", 128), ("bf16", 128), ("bf16", 64)])
def test_iglp_true_builds_lowers_and_emits_the_intrinsic(dtype, d):
    """The ``iglp=True`` arm must actually BUILD, LOWER and emit the intrinsic.

    Until this test existed the True arm of ``if spec.iglp:`` had never been
    executed by anything -- it was a module constant nobody flipped. It is now a
    user-settable knob, and shipping a never-executed codegen branch as a knob is the
    highest silent-wrong-answer risk in the struct: a knob that quietly emits nothing
    turns a sweep point into a duplicate of the baseline that is reported as a
    measurement of iglp.

    Asserted, in order: the intrinsic reaches the lowered IR as a real ``call``
    (a ``declare`` alone would mean it was emitted and then dropped), it is placed
    exactly once (the runbook §8.4 placement is one directive at the top of the main
    loop, not one per unrolled step), it is ABSENT at the default, and the kernel name
    differs -- without which the name-keyed ``_DENSE_LAUNCHER_CACHE`` would hand the
    iglp build the non-iglp HSACO and the A/B would compare a kernel with itself.
    Run on the cfvst path (fp16 D128, the only one with in-loop ds_write traffic to
    interleave) and on two naive-V configs, since the emission is unconditional.
    """
    off = _spec(head_size=d, dtype=dtype, iglp=False)
    on = _spec(head_size=d, dtype=dtype, iglp=True)

    ok, why = supports_attention_dense(on, arch="gfx942")
    assert ok, f"iglp=True must be in scope: {why}"

    kd_on = build_attention_dense(on, arch="gfx942")
    kd_off = build_attention_dense(off, arch="gfx942")
    ir_on = _lower(kd_on)
    ir_off = _lower(kd_off)

    assert ir_on.count("call void @llvm.amdgcn.iglp.opt") == 1, (
        "iglp=True must emit exactly one llvm.amdgcn.iglp.opt CALL (one scheduler "
        "directive at the top of the main-loop body, per optimization_runbook §8.4)"
    )
    assert "iglp" not in ir_off, "the shipped default must emit no iglp directive"

    # identity: name AND body must both move, together.
    assert kd_on.name != kd_off.name
    assert kd_on.name == gfx942_kernel_name(on)
    assert kd_on.name.endswith("_iglp1")
    assert _ir_body_sha(on) != _ir_body_sha(off)


# --------------------------------------------------------------------------- #
# Performance-only codegen knobs (keyword-only, default = shipped kernel)
# --------------------------------------------------------------------------- #
_CODEGEN_KNOB_DEFAULTS = {
    "lds_num_buffers": 1,
    "v_reg_prefetch": False,
    "iglp_mode": 0,
    "pv_loop_order": "d_major",
    "o_store_width": 4,
    "pv_priority": 0,
    "pv_sched_fence_mask": None,
    "causal_diag_split": False,
    "qk_lookahead": False,
}
_CODEGEN_KNOB_TOKENS = (
    "_kdb1",
    "_vpf1",
    "_iglpm",
    "_pvkmaj",
    "_osw",
    "_prio",
    "_fence",
    "_dsplit",
    "_qkla",
)


def _mfma_calls(ir: str) -> int:
    return len(re.findall(r"call <\d+ x float> @llvm\.amdgcn\.mfma", ir))


def _global_stores(ir: str) -> list:
    return [ln for ln in ir.splitlines() if "store" in ln and "addrspace(1)" in ln]


def test_codegen_knobs_are_keyword_only_with_shipped_defaults():
    params = inspect.signature(Gfx942AttentionDenseSpec).parameters
    for name, default in _CODEGEN_KNOB_DEFAULTS.items():
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name
        assert params[name].default == default, name
    name = gfx942_kernel_name(_spec())
    assert not any(tok in name for tok in _CODEGEN_KNOB_TOKENS), name


@pytest.mark.parametrize(
    "overrides, token, marker",
    [
        (
            dict(iglp=True, iglp_mode=1),
            "_iglp1_iglpm1",
            "call void @llvm.amdgcn.iglp.opt(i32 1)",
        ),
        (dict(pv_loop_order="k_major"), "_pvkmaj", None),
        (dict(o_store_width=2), "_osw2", "store <2 x bfloat>"),
        (dict(o_store_width=1), "_osw1", "store <1 x bfloat>"),
        (dict(pv_priority=2), "_prio2", "call void @llvm.amdgcn.s.setprio(i16 2)"),
        (
            dict(pv_sched_fence_mask=0x8),
            "_fence8",
            "call void @llvm.amdgcn.sched.barrier(i32 8)",
        ),
        (dict(pv_sched_fence_mask=0x108), "_fence108", None),
        (dict(causal_diag_split=True), "_dsplit", None),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_codegen_knob_moves_ir_and_name_together(overrides, token, marker):
    base = _spec()
    alt = _spec(**overrides)
    ok, why = supports_attention_dense(alt, arch="gfx942")
    assert ok, why

    kd = build_attention_dense(alt, arch="gfx942")
    assert kd.name == gfx942_kernel_name(alt)
    assert kd.name.endswith(token), kd.name
    assert _ir_body_sha(alt) != _ir_body_sha(base)
    if marker is not None:
        # Store markers are matched on the global (output) stores only: the
        # transposed-V path also writes <2 x elem> vectors to LDS.
        def text(ir):
            return "\n".join(_global_stores(ir)) if marker.startswith("store ") else ir

        assert marker in text(_lower(kd))
        assert marker not in text(_lower(build_attention_dense(base, arch="gfx942")))


def test_o_store_width_splits_every_store():
    base_ir = _lower(build_attention_dense(_spec(), arch="gfx942"))
    n4 = len(_global_stores(base_ir))
    assert n4 == 4 * 4  # D_TILES * groups at D128
    for width, align in ((2, 4), (1, 2)):
        ir = _lower(build_attention_dense(_spec(o_store_width=width), arch="gfx942"))
        stores = _global_stores(ir)
        assert len(stores) == n4 * 4 // width
        assert all(f"align {align}" in ln for ln in stores)


def test_pv_loop_order_only_reorders_the_pv_mfmas():
    base_ir = _lower(build_attention_dense(_spec(), arch="gfx942"))
    kmaj_ir = _lower(
        build_attention_dense(_spec(pv_loop_order="k_major"), arch="gfx942")
    )
    assert _mfma_calls(kmaj_ir) == _mfma_calls(base_ir)
    assert _global_stores(kmaj_ir) == _global_stores(base_ir)


def test_pv_priority_brackets_the_pv_mfmas():
    ir = _lower(build_attention_dense(_spec(pv_priority=3), arch="gfx942"))
    raise_at = ir.index("call void @llvm.amdgcn.s.setprio(i16 3)")
    drop_at = ir.index("call void @llvm.amdgcn.s.setprio(i16 0)")
    assert ir.count("call void @llvm.amdgcn.s.setprio(i16 3)") == 1
    assert ir.count("call void @llvm.amdgcn.s.setprio(i16 0)") == 1
    assert raise_at < drop_at
    assert _mfma_calls(ir[raise_at:drop_at]) == 4 * 8  # D_TILES * KK_STEPS


@pytest.mark.parametrize(
    "extra",
    [dict(), dict(persistent=True, num_persistent=228, seqlen_q=4096, seqlen_kv=4096)],
    ids=["grid", "persistent"],
)
def test_causal_diag_split_emits_an_unmasked_body_and_a_masked_tail(extra):
    base = _spec(dtype="fp16", num_query_heads=32, **extra)
    split = dataclasses.replace(base, causal_diag_split=True)
    base_ir = _lower(build_attention_dense(base, arch="gfx942"))
    split_ir = _lower(build_attention_dense(split, arch="gfx942"))
    assert _mfma_calls(split_ir) == 2 * _mfma_calls(base_ir)
    # One causal-mask compare per S element (N_SUB * 16), in the masked tail only.
    assert split_ir.count("icmp sle") == base_ir.count("icmp sle") == 2 * 16


def test_lazy_rescale_is_inert_on_gfx942():
    """This body always rescales; only the shared kernel_name() reads the field."""
    on, off = _spec(lazy_rescale=True), _spec(lazy_rescale=False)
    assert _ir_body_sha(on) == _ir_body_sha(off)
    assert gfx942_kernel_name(on).replace("_lazyrs", "") == gfx942_kernel_name(off)
    assert gfx942_kernel_name(on) != gfx942_kernel_name(off)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(lds_num_buffers=2), "lds_num_buffers"),
        (dict(v_reg_prefetch=True), "v_reg_prefetch"),
        (dict(lds_num_buffers=0), "lds_num_buffers"),
        (dict(iglp_mode=1), "iglp_mode only applies with iglp=True"),
        (dict(iglp=True, iglp_mode=2), "iglp_mode must be 0 or 1"),
        (dict(pv_loop_order="n_major"), "pv_loop_order"),
        (dict(o_store_width=3), "o_store_width"),
        (dict(o_store_width=8), "o_store_width"),
        (dict(dtype="fp16", o_store_width=1), "bf16-only"),
        (dict(dtype="fp16", o_store_width=2), "bf16-only"),
        (dict(pv_priority=4), "pv_priority"),
        (dict(pv_priority=-1), "pv_priority"),
        (dict(pv_sched_fence_mask=0x800), "pv_sched_fence_mask"),
        (dict(pv_sched_fence_mask=-1), "pv_sched_fence_mask"),
        (dict(iglp=True, pv_sched_fence_mask=0), "exclusive"),
        (dict(causal=False, causal_diag_split=True), "causal_diag_split"),
        (dict(sliding_window=128, causal_diag_split=True), "causal_diag_split"),
    ],
)
def test_codegen_knob_rejections(overrides, reason):
    spec = _spec(**overrides)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert not ok
    assert reason in why
    with pytest.raises(ValueError, match="unsupported gfx942 attention_dense spec"):
        build_attention_dense(spec, arch="gfx942")


# --------------------------------------------------------------------------- #
# P4 persistent grid-stride variant
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("decode", _PERSIST_DECODES)
def test_persistent_builds_for_both_decodes(dtype, d, decode):
    """P4: the persistent grid-stride body builds for every in-scope config and every
    work-decode order. The decode is a build-time (Python) branch, so each must emit;
    GPU numeric correctness (the decode bijection) is verified in the live cohort."""
    spec = _spec(
        **{
            "head_size": d,
            "dtype": dtype,
            "persistent": True,
            "num_persistent": 228,
            **_decode_kw(decode),
        }
    )
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    kernel = build_attention_dense(spec, arch="gfx942")
    assert kernel is not None


def test_persistent_kernel_name_carries_the_persist_tag():
    """The persistent identity must be in the name: a persistent and a default spec
    that agree on every other field compile to different binaries (different grid +
    body), so a shared name would collide in the launcher/HSACO cache."""
    default = _spec(head_size=128, dtype="fp16")
    persist = _spec(head_size=128, dtype="fp16", persistent=True, num_persistent=304)
    assert "persist304" in gfx942_kernel_name(persist)
    assert "persist" not in gfx942_kernel_name(default)
    assert gfx942_kernel_name(persist) != gfx942_kernel_name(default)


def test_persistent_and_default_share_one_inner_body():
    """The refactor factored the per-work-item compute into a single ``_run_work_item``
    used by both grids, so the two bodies must contain the SAME per-tile op mix (the
    32x32x8 QK/PV MFMAs and the softmax exps). Persistent only adds the outer
    grid-stride ``scf.for`` and the work decode; it must not drop or duplicate the
    inner MFMA/exp work relative to the default grid."""
    default = _spec(head_size=128, dtype="fp16")
    persist = _spec(head_size=128, dtype="fp16", persistent=True, num_persistent=304)
    kd = build_attention_dense(default, arch="gfx942")
    kp = build_attention_dense(persist, arch="gfx942")
    nd = [n for op in kd.body.ops for n in _walk_op_names(op)]
    npp = [n for op in kp.body.ops for n in _walk_op_names(op)]
    # same count of the heavy inner ops (per-tile MFMA + softmax exp), since the inner
    # loop body is shared verbatim.
    for op in ("math.exp2_fast", "arith.cast_f32_to"):
        assert nd.count(op) == npp.count(op), (
            f"{op}: default={nd.count(op)} persistent={npp.count(op)} -- the shared "
            "inner body diverged"
        )
    # persistent has exactly one MORE scf.for (the outer grid-stride loop).
    assert npp.count("scf.for") == nd.count("scf.for") + 1


# The divisors each resolved persistent decode order divides by in the grid-stride
# loop, in kernarg order. Restated (not imported) on purpose: this IS the ABI.
_EXPECTED_FASTDIV_DIVISORS = {
    "bt_hkv_minor": ("batch", "num_query_heads"),
    "hkv_major": ("batch", "gqa", "nqb"),
    "hq_minor_swz": ("nqb", "num_query_heads", "gqa"),
    "qb_major": ("batch", "num_query_heads", "gqa"),
    "xcd_local": ("nqb", "num_query_heads", "gqa"),
}


def _fastdiv(n: int, magic_i32: int, shift: int) -> int:
    """Host model of the kernel's decode divide: ``(umulhi(n, magic) + n) >> shift``,
    with the magic read back from its two's-complement i32 kernarg as unsigned."""
    return (((n * (magic_i32 & 0xFFFFFFFF)) >> 32) + n) >> shift


@pytest.mark.parametrize("decode", _PERSIST_DECODES)
def test_persistent_kernarg_abi_carries_the_fastdiv_pairs(decode):
    """The persistent kernarg ABI is the five shape params, then one
    ``<divisor>_magic`` / ``<divisor>_shift`` i32 pair per divisor of the RESOLVED
    decode order, then the 12 stride i32s -- in the signature, in the built
    kernel's params and in the runtime args, all in one order. A skew mis-binds
    kernargs and corrupts results on GPU only.

    The values are checked two ways: equal to
    :func:`rocke.helpers.magic_division.calculate_magic_numbers` for the divisor (magic
    packed as its two's-complement i32), and -- through the host model of the
    in-kernel divide -- exact for dividends up to just under the 2**30 bound. Non-pow2
    divisors throughout (B=3, NQB=13, Hq=40, gqa=5), so the magic is not the trivial
    pow2 one; hq_minor_swz pairs query blocks under causal masking, so it takes
    NQB=14.
    """
    from rocke.helpers.magic_division import calculate_magic_numbers

    nqb = 14 if decode == "hq_minor_swz" else 13
    hq = 40
    spec = _persistent_spec(
        **{
            **_decode_kw(decode),
            "batch": 3,
            "seqlen_q": nqb * _BLOCK_M,
            "seqlen_kv": 4096,
            "num_query_heads": hq,
            "num_kv_heads": 8,
        }
    )
    assert supports_attention_dense(spec, arch="gfx942")[0]
    divisors = _EXPECTED_FASTDIV_DIVISORS[decode]
    assert spec.fastdiv_divisors == divisors
    pairs = tuple(f"{d}_{p}" for d in divisors for p in ("magic", "shift"))
    assert spec.runtime_kernarg_fields == spec.runtime_param_fields + pairs

    # The strides are not shape kernargs of the spec: they follow them.
    abi = spec.runtime_kernarg_fields + DENSE_STRIDE_NAMES
    head = ("q_ptr", "k_ptr", "v_ptr", "o_ptr", "scale")
    sig = attention_dense_signature(spec)
    assert tuple(p["name"] for p in sig) == head + abi
    assert all(p["type"] == "i32" for p in sig[len(head) :])
    kd = build_attention_dense(spec, arch="gfx942")
    assert tuple(p.name for p in kd.params) == head + abi

    args = attention_dense_runtime_args(spec)
    assert tuple(args) == abi
    assert {n: args[n] for n in DENSE_STRIDE_NAMES} == packed_launch_strides(spec)
    value = {"batch": 3, "num_query_heads": hq, "gqa": hq // 8, "nqb": nqb}
    for d in divisors:
        magic, shift = calculate_magic_numbers(value[d])
        assert -(1 << 31) <= args[f"{d}_magic"] < (1 << 31), "magic must fit an i32"
        assert args[f"{d}_magic"] & 0xFFFFFFFF == magic
        assert args[f"{d}_shift"] == shift
        top = FASTDIV_DIVIDEND_LIMIT - 1
        for n in (*range(0, 4 * value[d] + 3), top - value[d], top - 1, top):
            assert _fastdiv(n, args[f"{d}_magic"], shift) == n // value[d], (d, n)


def test_non_persistent_kernarg_abi_has_no_fastdiv_pairs():
    """The default grid divides once per CTA, so its ABI is exactly the shape
    params followed by the 12 stride i32s -- a stray fast-division pair there would
    shift nothing in the body but would be a kernarg the launcher fills and the
    kernel never declared."""
    spec = _spec(head_size=128, dtype="fp16")
    assert spec.fastdiv_divisors == ()
    assert spec.runtime_kernarg_fields == spec.runtime_param_fields
    assert (
        tuple(attention_dense_runtime_args(spec))
        == spec.runtime_param_fields + DENSE_STRIDE_NAMES
    )


def test_auto_persist_decode_keys_on_the_resolved_order():
    """With the shape out of the cache key, ``persist_decode="auto"`` must be keyed
    by the order it RESOLVES to -- the order picks the work-decode body, so keying on
    the raw ``"auto"`` would let two shapes that resolve differently share one slot
    and serve one decode's binary for the other.

    gqa=4, NQB=16, NP=228: batch below the XCD count resolves to bt_hkv_minor, and
    at B=8 the per-kv-head work 64*B is past 2*NP, so hkv_major. Same-order shapes
    share key, name and body; cross-order shapes differ in all three; and an
    ``"auto"`` that resolves to an order is the SAME kernel as that order spelled
    explicitly.
    """
    by_batch = {
        b: _persistent_spec(batch=b, persist_decode="auto") for b in (1, 2, 8, 16)
    }
    order = {b: s.resolved_persist_decode for b, s in by_batch.items()}
    assert order == {
        1: "bt_hkv_minor",
        2: "bt_hkv_minor",
        8: "hkv_major",
        16: "hkv_major",
    }

    def ident(spec):
        return (
            attention_dense_cache_key(spec, arch="gfx942"),
            gfx942_kernel_name(spec),
            _ir_body_sha(spec),
        )

    ids = {b: ident(s) for b, s in by_batch.items()}
    assert ids[1] == ids[2]
    assert ids[8] == ids[16]
    lo, hi = ids[1], ids[8]
    assert all(a != b for a, b in zip(lo, hi)), "key, name and body must all split"
    assert "hkvmaj" in hi[1] and "hkvmaj" not in lo[1]
    for b, resolved in ((1, "bt_hkv_minor"), (8, "hkv_major")):
        explicit = dataclasses.replace(by_batch[b], persist_decode=resolved)
        assert ident(explicit) == ids[b]
    # The fast-division ABI follows the resolved order as well.
    assert by_batch[1].fastdiv_divisors == _EXPECTED_FASTDIV_DIVISORS["bt_hkv_minor"]
    assert by_batch[8].fastdiv_divisors == _EXPECTED_FASTDIV_DIVISORS["hkv_major"]


def test_persistent_runtime_args_reject_work_past_the_fastdiv_bound():
    """The in-kernel fast division is exact only for dividends below 2**30, and every
    decode dividend is below W = NQB*Hq*B. Past the bound the quotient is silently
    wrong, so ``attention_dense_runtime_args`` must raise rather than hand the kernel
    a work-item count it decodes incorrectly. Boundary pinned on both sides; the
    default grid has no fast division and so no such bound."""
    assert FASTDIV_DIVIDEND_LIMIT == 1 << 30
    per_batch = (4096 // _BLOCK_M) * 32  # NQB * Hq of the persistent base
    at_limit = FASTDIV_DIVIDEND_LIMIT // per_batch
    assert at_limit * per_batch == FASTDIV_DIVIDEND_LIMIT
    for decode in ("qb_major", "hkv_major"):
        under = _persistent_spec(batch=at_limit - 1, persist_decode=decode)
        assert attention_dense_runtime_args(under)["batch"] == at_limit - 1
        with pytest.raises(ValueError, match=r"2\*\*30"):
            attention_dense_runtime_args(
                _persistent_spec(batch=at_limit, persist_decode=decode)
            )
    default = dataclasses.replace(_persistent_spec(batch=at_limit), persistent=False)
    assert attention_dense_runtime_args(default)["batch"] == at_limit


def test_dispatch_persistent_auto_turns_on_for_d128_only():
    """P4 dispatch: the default spec turns persistent on at D128 for any Sq and
    batch (num_persistent defaulted to 304), and stays off at D64. The
    ``persistent`` knob is honored; gfx950 keeps its 256 default and is otherwise
    untouched."""
    from dispatch.attention import (
        AttentionRequest,
        attention_tuning_spec,
        tuning_spec_with_knobs,
    )

    def _dense_spec(req, **knobs):
        if knobs:
            return tuning_spec_with_knobs(req, "gfx942_dense", knobs).kernel_spec
        return attention_tuning_spec(req, "gfx942_dense").kernel_spec

    def _dense_spec_gfx950(req):
        return attention_tuning_spec(req, "gfx950_dense_grid").kernel_spec

    def _req(sq, arch, d=128):
        return AttentionRequest(
            batch=1,
            nhead_q=16,
            nhead_k=4,
            seqlen_q=sq,
            seqlen_k=sq,
            hdim_q=d,
            hdim_v=d,
            arch=arch,
            mask_type=1,
            dtype="fp16",
        )

    # gfx942 num_persistent defaulted to the 304-CU part's CU count.
    assert _dense_spec(_req(8192, "gfx942")).num_persistent == 304
    # default: on at D128 whatever the Sq, off at D64.
    assert _dense_spec(_req(2048, "gfx942")).persistent is True
    assert _dense_spec(_req(8192, "gfx942")).persistent is True
    assert _dense_spec(_req(8192, "gfx942", d=64)).persistent is False
    # the persistent knob is honored.
    assert _dense_spec(_req(8192, "gfx942"), persistent=False).persistent is False
    assert _dense_spec(_req(256, "gfx942"), persistent=True).persistent is True
    # gfx950 untouched: keeps the 256 default (not the gfx942 304 override).
    assert _dense_spec_gfx950(_req(8192, "gfx950")).num_persistent == 256


# --------------------------------------------------------------------------- #
# run_attention_dense_torch entry point (guard logic; numeric lane is on-GPU)
# --------------------------------------------------------------------------- #
def test_run_attention_dense_torch_rejects_unsupported_spec():
    """The framework entry raises (not silently no-ops) for a supported-by-dataclass
    but out-of-scope spec. varlen is dataclass-valid but rejected by
    supports_attention_dense, so the entry must raise NotImplementedError before any
    compile/launch is attempted (rather than launching a kernel that does not exist)."""
    spec = _spec(head_size=128, dtype="fp16", varlen=True)
    with pytest.raises(NotImplementedError, match="unsupported|varlen"):
        run_attention_dense_torch(
            spec=spec, q=None, k=None, v=None, out=None, scale=0.1
        )


def test_run_attention_dense_torch_rejects_cu_seqlens():
    """gfx942 attention_dense is dense-only (varlen rejected), so the ABI has no
    cu_seqlens args; passing them is a caller error, not a silently-ignored kwarg."""
    spec = _spec(head_size=128, dtype="fp16")
    with pytest.raises(ValueError, match="cu_seqlens"):
        run_attention_dense_torch(
            spec=spec,
            q=None,
            k=None,
            v=None,
            out=None,
            scale=0.1,
            cu_seqlens_q=[0, 128],
        )


def test_dispatched_fp8_specs_have_a_representative_golden_row():
    """Every fp8 chunked-prefill spec dispatch SHIPS is pinned by the IR golden.

    The representative golden's fp8 bottom-right rows are hand-written knobs, so
    nothing stops them from drifting off what the factory actually builds. They
    did: the rows pinned ``kv_segments=8`` while the factory RESOLVES 4 from the
    shape, which left the shipped two-loop diag-split body -- the one a chunked
    prefill launches -- with no golden at all, and a golden on a body nothing
    launches reading as coverage.

    So this asserts the pairing from the dispatch side rather than trusting the
    comment: each name the factory produces for a bottom-right fp8 request must
    appear among the kernel names the golden recorded. It deliberately checks
    NAMES, not hashes -- the name carries every knob that splits the symbol, so
    a resolved value moving is exactly what it catches, and the hashes stay the
    harness's business.

    Skips where the golden is not on disk (an installed test tree without the
    platform sources), because a missing file is not a drift.
    """
    import json

    from rocke.assets import platform_root

    from dispatch.attention import (
        AttentionMaskType,
        AttentionRequest,
        attention_tuning_spec,
    )

    golden = (
        platform_root()
        / "tests"
        / "golden"
        / "rocke_representative_ir_sha256"
        / "attention_dense.json"
    )
    if not golden.is_file():
        pytest.skip(f"representative golden not in this tree: {golden}")
    recorded = set()

    def _collect(node):
        if isinstance(node, dict):
            name = node.get("kernel_name")
            if isinstance(name, str):
                recorded.add(name)
            for value in node.values():
                _collect(value)
        elif isinstance(node, list):
            for value in node:
                _collect(value)

    _collect(json.loads(golden.read_text()))
    assert recorded, f"{golden} recorded no kernel names"

    missing = []
    for head_size in (64, 128):
        for emit_lse in (False, True):
            request = AttentionRequest(
                batch=1,
                nhead_q=32,
                nhead_k=8,
                seqlen_q=512,
                seqlen_k=4096,
                hdim_q=head_size,
                hdim_v=head_size,
                arch="gfx942",
                mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
                dtype="bf16",
                emit_lse=emit_lse,
                use_fp8=True,
                fp8_fnuz=True,
            )
            spec = attention_tuning_spec(request, "gfx942_dense").kernel_spec
            name = spec.kernel_name()
            if name not in recorded:
                missing.append(
                    f"D{head_size} emit_lse={emit_lse}: {name} "
                    f"(kv_segments={spec.kv_segments}, block_m={spec.block_m}, "
                    f"causal_diag_split={spec.causal_diag_split})"
                )
    assert not missing, (
        "the gfx942 dense factory ships fp8 chunked-prefill specs with no row in "
        f"{golden.name}; add or correct the matching rows in "
        "platform/tests/instances/rocke_ir_parity_harness.py and re-bless:\n  "
        + "\n  ".join(missing)
    )
