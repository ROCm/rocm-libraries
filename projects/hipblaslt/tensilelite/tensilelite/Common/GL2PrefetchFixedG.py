# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Fixed GL2-prefetch instruction count (G) per datatype, for PrefetchGL2FixedG.

G is the number of global_prefetch_b8 one workgroup issues per prefetch group, summed
over the prefetched tensors (A, B, MX scales). With PrefetchGL2FixedG the kernel always
issues exactly this many, whatever ClusterDim is (see Components/GL2Prefetch.py), so the
count no longer depends on the cluster shape.

Values are the worst case over the gfx1250 hipBLASLt logic corpus (Logic/asm_full/gfx1250,
gfx1250-strict; 9811 kernels with PrefetchGL2 > 0), taking every kernel's G at the smallest
cluster (ClusterDim [1, 1]), which is the largest G a kernel of that datatype can need at any
ClusterDim. Measured with the real GL2PrefetchLoad.init (TLU and non-TLU, MX scales included).

Imports nothing: ``Solution`` and ``Components`` both use it.
"""

# (DataTypeA, DataTypeB, MX scaled) -> G.  DataType strings are str(DataType).
FIXED_G = {
    ("H",  "H",  False): 10,
    ("B",  "B",  False): 10,
    ("F4", "F4", True):  10,
    ("F8", "F8", False): 9,
    ("F8", "F8", True):  8,
    ("S",  "S",  False): 5,
    ("B8", "B8", False): 5,
    ("B8", "F8", False): 5,
    ("F8", "B8", False): 5,
    ("I8", "I8", False): 5,
}


def fixedGKey(problemType) -> tuple:
    return (str(problemType["DataTypeA"]), str(problemType["DataTypeB"]),
            bool(problemType["MXBlockA"] or problemType["MXBlockB"]))


def fixedG(problemType) -> int:
    """The fixed G of the problem's datatypes, or 0 if the table has no entry."""
    return FIXED_G.get(fixedGKey(problemType), 0)
