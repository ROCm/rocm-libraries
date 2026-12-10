# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The host check that a kernel output has storage of its own.

The attention kernels write an output (O, the LSE) while other workgroups still
read the inputs (Q, K, V, the additive bias, the sinks, the offsets and the
block table) and write the other outputs, and declare their output pointers
``noalias``. An output whose bytes meet another array's therefore gives a wrong
result that can change from run to run, with no fault.
:func:`refuse_output_aliasing` is the one check every runner asks for the arrays
it describes with :func:`rocke.runtime.device_array.array_info`; the dense
runners' check of O against Q, K and V, which also takes raw addresses, is
``kernels.common._attention_dense_strides``'s.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["refuse_output_aliasing"]


def refuse_output_aliasing(
    output_name: str, output: object, others: Mapping[str, object | None]
) -> None:
    """Raise ``ValueError`` when the bytes of ``output`` meet those of an array
    in ``others`` (name -> array; ``None`` entries are skipped).

    Every array is anything :func:`rocke.runtime.device_array.array_info`
    describes. Spans are compared, holes included
    (:meth:`~rocke.runtime.device_array.ArrayInfo.overlaps`), so an output
    interleaved with an input without sharing an element is refused too: the
    conservative answer. When every entry of ``others`` is ``None`` the output
    is not looked at, so a launch without such arrays may pass a raw address.
    The check reads addresses only; that the arrays share one device is each
    caller's own check.
    """
    present = {name: array for name, array in others.items() if array is not None}
    if not present:
        return
    from rocke.runtime.device_array import array_info

    written = array_info(output)
    for name, array in present.items():
        other = array_info(array)
        if written.overlaps(other):
            (start, end), (other_start, other_end) = (
                written.byte_span(),
                other.byte_span(),
            )
            raise ValueError(
                f"{output_name} overlaps {name}: {output_name} bytes "
                f"[{start:#x}, {end:#x}) meet {name} bytes "
                f"[{other_start:#x}, {other_end:#x}), expected storage of its own "
                f"(the kernel writes {output_name} while other workgroups still use "
                f"{name})"
            )
