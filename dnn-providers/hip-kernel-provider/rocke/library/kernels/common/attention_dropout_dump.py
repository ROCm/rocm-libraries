# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dropout keep mask as a dense FLOAT ``[B, Hq, Sq, Skv]`` tensor (hipDNN's RNG dump).

hipDNN checks the dump over every element (each 0 or 1, keep rate near
``1 - p``) and then runs its reference with the dump as the mask, so the dump
needs a draw for every element, also where the attention kernels never look:
KV tiles a causal or sliding-window mask skips, and rows and keys past a
ragged sequence's lengths. A separate kernel writes the whole plane instead,
with the attention kernels' helpers, so the bits are theirs. Sq and Skv are
the declared extents (SEM-015), so one dense plane also serves padded and
packed graphs.

One workgroup of ``block_threads`` per row ``(b * Hq + h) * Sq + i``; each
thread draws one Philox call (four consecutive keys) per step. Every shape is
a runtime value: one binary per arch, both under one kernel name.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass

from rocke.core.ir import F32, I32, I64, IRBuilder, KernelDef, PtrType
from rocke.helpers.attention_dropout import (
    dropout_keep,
    dropout_row_counter,
    dropout_words,
)
from rocke.helpers.rng import philox_counter_add
from rocke.helpers.spec import SignatureBuilder

from ._attention_dropout import (
    KEYS_PER_CALL,
    declare_dropout_params,
    dropout_launch_args,
    dropout_signature,
)

__all__ = [
    "AttentionDropoutDumpSpec",
    "attention_dropout_dump_grid",
    "attention_dropout_dump_signature",
    "build_attention_dropout_dump",
    "check_dropout_dump",
    "prepare_dropout_dump",
    "run_dropout_dump",
    "supports_attention_dropout_dump",
]

# (xor3, mad64) Philox round forms per arch, as its attention kernels draw them.
_ROUND_FORMS = {"gfx942": (False, False), "gfx950": (True, True)}


@dataclass(frozen=True)
class AttentionDropoutDumpSpec:
    """The dump kernel; the arch picks the Philox round forms.

    ``block_threads`` is the workgroup size; hipDNN's descriptors carry it as
    kernel metadata, and the launch takes its block from there.
    """

    block_threads: int = 256

    def __post_init__(self) -> None:
        n = self.block_threads
        # A power of two: the step count is a shift by its log2.
        if (
            not isinstance(n, numbers.Integral)
            or isinstance(n, bool)
            or not 64 <= n <= 1024
            or n & (n - 1)
        ):
            raise ValueError(
                f"attention dropout dump: block_threads must be a power of two "
                f"in [64, 1024], got {n!r}"
            )

    def kernel_name(self) -> str:
        return "rocke_attention_dropout_dump"


def _round_forms(arch: str) -> tuple[bool, bool]:
    forms = _ROUND_FORMS.get(arch)
    if forms is None:
        raise ValueError(
            f"attention dropout dump: arch must be one of "
            f"{', '.join(sorted(_ROUND_FORMS))}, got {arch!r}"
        )
    return forms


def supports_attention_dropout_dump(
    spec: AttentionDropoutDumpSpec, *, arch: str
) -> tuple[bool, str]:
    """Whether the dump builds for ``arch``; the spec checks its own fields. The
    descriptor packer asks before it builds."""
    del spec
    if arch not in _ROUND_FORMS:
        return False, f"no Philox round forms for {arch!r}"
    return True, ""


def build_attention_dropout_dump(
    spec: AttentionDropoutDumpSpec, *, arch: str
) -> KernelDef:
    xor3, mad64 = _round_forms(arch)
    b = IRBuilder(spec.kernel_name())
    block = spec.block_threads
    b.kernel.attrs["max_workgroup_size"] = block
    dump = b.param(
        "rng_dump", PtrType(F32, "global"), noalias=True, writeonly=True, align=4
    )
    st = declare_dropout_params(b, xor3=xor3, mad64=mad64)
    seqlen_kv = b.param("seqlen_kv", I32)

    row = b.zext(b.block_id_x(), I64)
    row_ctr = dropout_row_counter(
        b, offset_lo=st.offset_lo, offset_hi=st.offset_hi, row=row, max_sk=seqlen_kv
    )
    # The row's byte offset outgrows i32 on large planes; keys stay i32.
    row_bytes = b.mul(b.zext(seqlen_kv, I64), b.const_i64(4))
    row_dump = b.global_ptr_add(dump, b.mul(row, row_bytes))
    calls = b.lshr(b.add(seqlen_kv, b.const_i32(KEYS_PER_CALL - 1)), b.const_i32(2))
    steps = b.lshr(
        b.add(calls, b.const_i32(block - 1)), b.const_i32(block.bit_length() - 1)
    )
    one, zero = b.const_f32(1.0), b.const_f32(0.0)
    tid = b.thread_id_x()
    with b.scf_for(b.const_i32(0), steps, b.const_i32(1), iv_name="step") as step:
        call = b.add(b.mul(step, b.const_i32(block)), tid)
        with b.scf_if(b.cmp_lt(call, calls)):
            c_lo, c_hi = philox_counter_add(b, row_ctr[0], row_ctr[1], call)
            words = dropout_words(
                b,
                seed_lo=st.seed_lo,
                seed_hi=st.seed_hi,
                ctr_lo=c_lo,
                ctr_hi=c_hi,
                xor3=xor3,
                mad64=mad64,
            )
            key0 = b.mul(call, b.const_i32(KEYS_PER_CALL))
            for w, word in enumerate(words):
                key = b.add(key0, b.const_i32(w))
                value = b.select(dropout_keep(b, word, st.threshold), one, zero)
                # The last call of a row reaches past Skv when Skv % 4 != 0.
                with b.scf_if(b.cmp_lt(key, seqlen_kv)):
                    b.global_store(row_dump, key, value, align=4)
    return b.kernel


def attention_dropout_dump_signature(spec: AttentionDropoutDumpSpec) -> list:
    del spec
    sig = dropout_signature(SignatureBuilder().ptr("rng_dump", "fp32"))
    return sig.scalar("seqlen_kv", "i32").build()


def attention_dropout_dump_grid(
    spec: AttentionDropoutDumpSpec, mask_shape
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """``(grid, block)`` of the launch for ``mask_shape`` ``(B, Hq, Sq, Skv)``."""
    batch, heads, seqlen_q, _ = (int(n) for n in mask_shape)
    return (batch * heads * seqlen_q, 1, 1), (spec.block_threads, 1, 1)


_LAUNCHERS: dict = {}


def check_dropout_dump(rng_dump, *, mask_shape=None, others=None) -> tuple:
    """The dump's ``(B, Hq, Sq, Skv)``: a contiguous FP32 rank-4 device array of
    ``mask_shape`` (when given) overlapping none of ``others`` (name -> array or
    ``None``; scalars are skipped). Callers check before the attention launch,
    so a bad dump fails before anything is queued."""
    from rocke.runtime.device_array import array_info

    info = array_info(rng_dump)
    if info.dtype != "fp32":
        raise ValueError(f"rng_dump must have dtype float32, got {info.dtype}")
    if len(info.shape) != 4 or not all(n > 0 for n in info.shape):
        raise ValueError(
            f"rng_dump must be a non-empty [B, Hq, Sq, Skv], got {info.shape}"
        )
    if not info.is_contiguous():
        raise ValueError("rng_dump must be contiguous")
    if info.device is None:
        raise ValueError("rng_dump must be in device memory")
    if mask_shape is not None and info.shape != tuple(int(n) for n in mask_shape):
        raise ValueError(
            f"rng_dump shape {info.shape} != the attention mask's "
            f"(B, Hq, max_sq, max_sk) {tuple(mask_shape)}"
        )
    # The dispatch packet counts work-items in 32 bits.
    spec = AttentionDropoutDumpSpec()
    max_rows = ((1 << 32) - 1) // spec.block_threads
    if attention_dropout_dump_grid(spec, info.shape)[0][0] > max_rows:
        raise ValueError(
            f"rng_dump {info.shape} has more than {max_rows} rows "
            "(B * Hq * Sq), beyond the launch grid"
        )
    start, end = info.byte_span()
    for name, other in (others or {}).items():
        if other is None or isinstance(other, numbers.Number):
            continue
        o = array_info(other)
        if o.device != info.device:
            raise ValueError(f"rng_dump and {name} must be on the same device")
        if not o.numel:
            continue
        o_start, o_end = o.byte_span()
        if start < o_end and o_start < end:
            raise ValueError(f"rng_dump overlaps {name}")
    return info.shape


def _dropout_dump_launcher(arch: str):
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime import KernelLauncher

    launcher = _LAUNCHERS.get(arch)
    if launcher is None:
        spec = AttentionDropoutDumpSpec()
        art = compile_kernel(
            build_attention_dropout_dump(spec, arch=arch),
            arch=arch,
            capture_ir_text=False,
        )
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=attention_dropout_dump_signature(spec),
        )
        _LAUNCHERS[arch] = launcher
    return launcher


def prepare_dropout_dump(rng_dump, *, arch: str, mask_shape=None, others=None):
    """Check ``rng_dump`` and compile the dump kernel for ``arch``; returns
    ``launch(*, dropout_seed, dropout_offset, dropout_p, stream=0)``, which
    queues the write of the keep mask (1.0 kept, 0.0 dropped) and returns
    ``rng_dump``. Callers prepare before the attention launch, so a bad dump
    or a failed compile queues nothing.

    ``rng_dump`` is the caller's contiguous FP32 ``[B, Hq, Sq, Skv]`` device
    array; seed and offset take the forms of
    :func:`kernels.common._attention_dropout.dropout_launch_args`.
    ``mask_shape``, when given, is the ``(B, Hq, max_sq, max_sk)`` the attention
    launch draws its mask over: a dump of another shape would hold another mask.
    ``others`` names the arrays the dump must not overlap (the attention
    launch's inputs and outputs).
    """
    from rocke.runtime import LaunchConfig

    arch = str(arch)
    _round_forms(arch)
    shape = check_dropout_dump(rng_dump, mask_shape=mask_shape, others=others)
    launcher = _dropout_dump_launcher(arch)
    grid, block = attention_dropout_dump_grid(AttentionDropoutDumpSpec(), shape)

    def launch(*, dropout_seed, dropout_offset, dropout_p: float, stream: int = 0):
        drop_vals = dropout_launch_args(
            True,
            dropout_seed=dropout_seed,
            dropout_offset=dropout_offset,
            dropout_p=dropout_p,
            q=rng_dump,
            mask_shape=shape,
        )
        vals = {"rng_dump": rng_dump, "seqlen_kv": int(shape[3]), **drop_vals}
        config = LaunchConfig(grid=grid, block=block, stream=int(stream))
        launcher(vals, config=config)
        return rng_dump

    return launch


def run_dropout_dump(
    rng_dump,
    *,
    dropout_seed,
    dropout_offset,
    dropout_p: float,
    arch: str,
    stream: int = 0,
    mask_shape=None,
    others=None,
):
    """:func:`prepare_dropout_dump` and its launch in one call."""
    launch = prepare_dropout_dump(
        rng_dump, arch=arch, mask_shape=mask_shape, others=others
    )
    return launch(
        dropout_seed=dropout_seed,
        dropout_offset=dropout_offset,
        dropout_p=dropout_p,
        stream=stream,
    )
