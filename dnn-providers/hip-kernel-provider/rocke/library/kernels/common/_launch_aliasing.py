# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The host check that a kernel output has storage of its own.

The attention kernels write an output (O, the LSE) while other workgroups still
read the inputs (Q, K, V, the additive bias, the sinks, the offsets and the
block table) and write the other outputs, and declare their output pointers
``noalias``. An output whose bytes meet another array's therefore gives a wrong
result that can change from run to run, with no fault.

* :func:`refuse_span_overlap` is the one check, and the one refusal message, on
  byte spans already known: the dense runners' check of O against Q, K and V
  (``kernels.common._attention_dense_strides``), which also takes raw
  addresses, asks it.
* :func:`refuse_output_aliasing` asks it for arrays that
  :func:`rocke.runtime.device_array.array_info` describes: the LSE buffer
  against every array of the launch, and O against the bias, the sinks and the
  other optional inputs.

The span test itself is :func:`rocke.runtime.byte_spans.byte_spans_overlap`.
These checks stay in ``kernels``, not in the platform runtime, because the rule
they hold (which arrays a kernel still reads while it writes an output) is the
attention kernels' launch contract, not a property of device memory.
"""

from __future__ import annotations

from collections.abc import Mapping

from rocke.runtime.byte_spans import ByteSpan, byte_spans_overlap

__all__ = ["refuse_output_aliasing", "refuse_span_overlap"]


def _hex_span(span: ByteSpan) -> str:
    """``span`` as ``[0x..., 0x...)``, for a refusal message."""
    return f"[{span[0]:#x}, {span[1]:#x})"


def refuse_span_overlap(
    output_name: str,
    output_span: ByteSpan | None,
    spans: Mapping[str, ByteSpan | None],
) -> None:
    """Raise ``ValueError`` naming the first entry of ``spans`` (name -> byte
    span) that shares a byte with ``output_span``, the bytes the kernel writes
    as ``output_name``. A span of ``None`` (an unknown address) is skipped, and
    so is every entry when ``output_span`` is ``None``. Spans include holes, so
    an output interleaved with an input without sharing an element is refused
    too: the conservative answer."""
    if output_span is None:
        return
    for name, span in spans.items():
        if span is not None and byte_spans_overlap(output_span, span):
            raise ValueError(
                f"{output_name} overlaps {name} - {output_name} bytes "
                f"{_hex_span(output_span)}, {name} bytes {_hex_span(span)}, "
                f"expected no shared byte: the kernel writes {output_name} while "
                f"other workgroups still use {name}"
            )


def refuse_output_aliasing(
    output_name: str, output: object, others: Mapping[str, object | None]
) -> None:
    """Raise ``ValueError`` when the bytes of ``output`` meet those of an array
    in ``others`` (name -> array; ``None`` entries are skipped), through
    :func:`refuse_span_overlap` on their ``byte_span``.

    Every array is anything :func:`rocke.runtime.device_array.array_info`
    describes. When every entry of ``others`` is ``None`` the output is not
    looked at, so a launch without such arrays may pass a raw address. The
    check reads addresses only; that the arrays share one device is each
    caller's own check.
    """
    present = {name: array for name, array in others.items() if array is not None}
    if not present:
        return
    # device_array imports numpy, which a kernels module may not import at module
    # scope: the provider build imports kernels with the standard library only
    # (tests/test_build_time_imports.py).
    from rocke.runtime.device_array import array_info

    refuse_span_overlap(
        output_name,
        array_info(output).byte_span(),
        {name: array_info(array).byte_span() for name, array in present.items()},
    )
