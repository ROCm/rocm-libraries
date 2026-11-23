# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dense inference subset of the pinned AOTriton gfx1250 forward LUT."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

HEAD_TILES = (16, 32, 64, 128, 256)
DTYPES = ("bf16", "fp16", "fp32")
SEQ_BINS = (64, 256, 2048)
ALL_BINS = (1 << (len(SEQ_BINS) ** 2)) - 1
GRID_CU_MULTIP = 2
OPTIONS = {"num_warps": 8, "num_stages": 1, "waves_per_eu": 2}
TUNED_WARPS = 4

# Decoded from modules/flash/database/amd/gfx1250/attn_fwd.txtdb and
# .metadata/{attn_fwd/{functional,hsaco_options,psels},copts}.csv. No
# bias/dropout, PADDED_HEAD=0, Q-major [64,256,2048] x K-minor [64,256,2048].
# Symbols encode LUT ordinals 131/57/21 (plain) and 63/113/79 (causal).
_TILES = {"1": (16, 16), "2": (32, 32), "3": (64, 32)}
_LUT = {
    ("bf16", 16, False): "232212213",  # functional 1
    ("bf16", 32, False): "212322322",  # functional 5
    ("bf16", 64, False): "212222232",  # functional 13
    ("bf16", 128, False): "112132232",  # functional 25
    ("bf16", 256, False): "112112212",  # functional 41
    ("bf16", 16, True): "332333332",  # functional 45
    ("bf16", 32, True): "323333333",  # functional 47
    ("bf16", 64, True): "222333333",  # functional 51
    ("bf16", 128, True): "122322333",  # functional 57
    ("bf16", 256, True): "111322333",  # functional 65
    ("fp16", 16, False): "132223212",  # functional 67
    ("fp16", 32, False): "112212213",  # functional 71
    ("fp16", 64, False): "212232223",  # functional 79
    ("fp16", 128, False): "112222232",  # functional 91
    ("fp16", 256, False): "122112232",  # functional 107
    ("fp16", 16, True): "332333332",  # functional 111
    ("fp16", 32, True): "331333233",  # functional 113
    ("fp16", 64, True): "222333333",  # functional 117
    ("fp16", 128, True): "212321333",  # functional 123
    ("fp16", 256, True): "112311333",  # functional 131
    ("fp32", 16, False): "122132213",  # functional 133
    ("fp32", 32, False): "222222222",  # functional 137
    ("fp32", 64, False): "112222222",  # functional 145
    ("fp32", 128, False): "112332132",  # functional 157
    ("fp32", 256, False): "221322233",  # functional 173
    ("fp32", 16, True): "312333323",  # functional 177
    ("fp32", 32, True): "222323333",  # functional 179
    ("fp32", 64, True): "222111333",  # functional 183
    ("fp32", 128, True): "112222322",  # functional 189
    ("fp32", 256, True): "322332333",  # functional 197
}


@dataclass(frozen=True)
class Instance:
    dtype: str
    head_dim_max: int
    causal_type: int
    padded_head: int
    block_m: int
    block_n: int
    seq_bins: int
    vector_aligned: int = 0
    num_warps: int = OPTIONS["num_warps"]

    @property
    def name(self) -> str:
        alignment = "_a16" if self.vector_aligned else ""
        schedule = (
            f"_w{self.num_warps}" if self.num_warps != OPTIONS["num_warps"] else ""
        )
        return (
            f"attn_fwd_{self.dtype}_d{self.head_dim_max}_c{self.causal_type}"
            f"_p{self.padded_head}_m{self.block_m}_n{self.block_n}{alignment}{schedule}"
        )

    @property
    def persistent_type(self) -> int:
        return 2 if self.causal_type and self.num_warps == OPTIONS["num_warps"] else 0


def instances() -> list[Instance]:
    result = []
    for dtype, dim, causal in product(DTYPES, HEAD_TILES, range(3)):
        # Upstream uses its windowed functional (3) to represent both causal
        # diagonals. Its schedules apply to the equivalent dedicated variants.
        lut = _LUT[dtype, dim, bool(causal)]
        if len(lut) != len(SEQ_BINS) ** 2 or set(lut) - _TILES.keys():
            raise ValueError(f"invalid upstream LUT row for {dtype}/{dim}/{causal}")
        for tile in sorted(set(lut)):
            mask = sum(1 << i for i, selected in enumerate(lut) if selected == tile)
            result.append(Instance(dtype, dim, causal, 0, *_TILES[tile], mask))
            if dtype != "fp32":
                result.append(Instance(dtype, dim, causal, 0, *_TILES[tile], mask, 1))
        # There are no padded-head cells in the committed gfx1250 LUT. Start
        # with the most frequently selected corresponding exact schedule (tie:
        # first upstream cell), rather than introduce untested tile families.
        padded_tile = Counter(lut).most_common(1)[0][0]
        result.append(Instance(dtype, dim, causal, 1, *_TILES[padded_tile], ALL_BINS))
    # Guarded in the native matcher: short causal D=64 and long D=128.
    # Keep the upstream rows as fallbacks outside those measured windows.
    for dtype in ("bf16", "fp16"):
        for causal in (1, 2):
            # Short shapes use the first two Q bins and the first two K bins.
            result.append(
                Instance(dtype, 64, causal, 0, 32, 64, 0b000_011_011, 1, TUNED_WARPS)
            )
        for causal in range(3):
            result.append(
                Instance(dtype, 128, causal, 0, 64, 64, 1 << 8, 1, TUNED_WARPS)
            )
    return result
