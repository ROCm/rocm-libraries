# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GIR frame contract support for kernels written without the loop model.

`TokenDump` writes the memory-token stream of one kernel, the baseline every later step of the
token-to-contract migration is compared with. `Families` names the main-loop family a kernel
belongs to, the unit in which the migration hands kernels over. Nothing is re-exported here.
"""
