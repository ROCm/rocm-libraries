# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reload only peers while retaining the elected split's accumulator slice."""
from tensilelite.Components.Subtile import mxopt


def own_partial_in_registers_emit(writer, emit, value, scalar, address):
    labels = [writer.labels.getNameInc('MxoptOwnPartial'+str(part)) for part in range(4)]
    done = writer.labels.getNameInc('MxoptOwnPartialSum')
    for part in range(3):
        emit(f's_cmp_eq_u32 s[sgprStreamKLocalStart], {part*5}')
        emit(f's_cbranch_scc1 label_{labels[part]}')
    for part in range(3,-1,-1):
        emit(f'label_{labels[part]}:')
        mxopt.staged_packed_sum.staged_packed_sum_emit(emit, value, scalar, address, own=part)
        emit(f's_branch label_{done}')
    emit(f'label_{done}:')
