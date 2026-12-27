# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native grouped arguments: the kernarg block a grouped GEMM kernel reads instead of
packed records when the host sets bit 28 of the gemm count with ArgType 2.

The block is one 8-byte slot per input (SLOT_*), then the record fields after beta,
copied from the record template. A size slot holds a uniform value in bits 63:32
(bits 31:0 zero), or an array's address minus valueOffset(slot) with bits 1:0 the
element size in dwords. Scalar loads ignore address bits 1:0, so gemm g's value is
one load at base + 4 * g * (bits 1:0) + valueOffset(slot), base being the slot for
an array and the kernarg segment for a uniform value. Alpha and beta are encoded the
same way: a uniform value, one device value (bits 1:0 = 1) or an array of per-group
pointers (bits 1:0 = 2). Pointer slots hold arrays of 8-byte pointers. The uniform
MX parameters are log2 of the K elements per scale in bits 7:0, the free dimension
multiple - 1 in 15:8, and the K elements per scale * K block multiple - 1 in 31:16.

A leading dimension of 0 means packed (the rows, at least 1), which is what the rows
slots are for. The host passes the rows for a uniform 0.

hipBLASLt builds the block (rocblaslt_grouped_matmul.cpp, namespace nativeargs).
"""

NATIVE_FLAG_BIT = 28
# Over the ArgType 2 records pointer, Synchronizer and Workspace, which a native kernel
# never reads; the M and N slots then land in the preloaded SGPRs.
NATIVE_BASE = 16

SLOT_M, SLOT_N, SLOT_K, SLOT_A_ROWS, SLOT_LDA, SLOT_B_ROWS, SLOT_LDB, SLOT_C_ROWS, SLOT_LDC, SLOT_LDD = range(10)
SLOT_ALPHA, SLOT_BETA = 10, 11
SLOT_A, SLOT_B, SLOT_C, SLOT_D = 12, 13, 14, 15
SLOT_MXSA, SLOT_MXSB, SLOT_MX_PARAMS = 16, 17, 18


def slotCount(mx: bool) -> int:
  return 19 if mx else 16


def slotOffset(slot: int) -> int:
  return NATIVE_BASE + 8 * slot


def valueOffset(slot: int) -> int:
  """Kernarg offset of a uniform value, the high dword of its slot."""
  return slotOffset(slot) + 4


def recordTailOffset(mx: bool) -> int:
  """Record offset of the first field after beta (DeviceUserArguments)."""
  return 144 if mx else 112


def recordSize(mx: bool) -> int:
  return 228 if mx else 196


def pseudoRecordOffset(mx: bool) -> int:
  """Kernarg offset of the pseudo-record whose tail is the copied record tail."""
  return NATIVE_BASE + 8 * slotCount(mx) - recordTailOffset(mx)


def nativeEnd(mx: bool) -> int:
  """Kernarg offset just past the block; the kernel declares arguments up to here."""
  return NATIVE_BASE + 8 * slotCount(mx) + recordSize(mx) - recordTailOffset(mx)
