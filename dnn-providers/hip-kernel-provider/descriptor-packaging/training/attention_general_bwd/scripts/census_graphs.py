# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Realistic dense (BSHD/BHSD) SdpaBackward graphs around the rocKE backward census.

For every non-THD, unpadded census cell: both dense layouts, sequence lengths x{0.5, 1, 2} and
batch x{1, 2}, kept when the engine accepts the graph on <arch> (rocKE's engine verdict, the
same the C++ engine mirrors) and Q holds at most --max-elems elements. Writes SDK-dialect graph
JSON (convert it with graph_json_to_fb.cpp) and an index with facets.

usage: census_graphs.py <arch> <out dir> [--max-elems N]
"""

import argparse
import collections
import dataclasses
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[6]
HKP = REPO / "dnn-providers/hip-kernel-provider"
ROCKE = HKP / "rocke"
sys.path[:0] = [str(ROCKE / "platform/python"), str(ROCKE / "library")]

from benchmarks.common import attention_bwd_bench as bb  # noqa: E402
from benchmarks.common import attention_bwd_rocke_arm as ra  # noqa: E402
from dispatch.attention_bwd import hipdnn as H  # noqa: E402

sys.path.insert(0, str(HKP / "descriptor-packaging/tools"))
import general_bwd_corpus as GC  # noqa: E402
from general_bwd_constants import FULL_CUS  # noqa: E402


class Stub:
    def __init__(self, strides):
        self._s = tuple(strides)
        self.dtype = "torch.int32"

    def stride(self, i=None):
        return self._s if i is None else self._s[i]

    def data_ptr(self):
        return 1 << 24


def tensors(cell):
    def dense(h, s):
        if cell.layout == "bhsd":
            return Stub((h * s * cell.d, s * cell.d, cell.d, 1))
        return Stub((s * h * cell.d, cell.d, h * cell.d, 1))

    q, k, v = (
        dense(cell.hq, cell.sq),
        dense(cell.hkv, cell.skv),
        dense(cell.h_v, cell.skv),
    )
    return {"q": q, "k": k, "v": v, "o": q, "do": q, "dq": q, "dk": k, "dv": v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=sorted(FULL_CUS))
    ap.add_argument("out")
    ap.add_argument("--max-elems", type=int, default=1 << 28)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    (out / "json").mkdir(parents=True, exist_ok=True)
    seen, index, verdicts = set(), [], collections.Counter()
    for base in bb.census_cells(bb.load_census()):
        if base.is_thd or base.padded_q is not None or base.padded_kv is not None:
            continue
        for layout in ("bshd", "bhsd"):
            for sscale in (0.5, 1, 2):
                for bscale in (1, 2):
                    sq = max(1, int(base.sq * sscale))
                    skv = max(1, int(base.skv * sscale))
                    cell = dataclasses.replace(
                        base, layout=layout, sq=sq, skv=skv, b=base.b * bscale
                    )
                    if cell.b * cell.hq * cell.sq * cell.d > args.max_elems:
                        verdicts["too_big"] += 1
                        continue
                    key = (
                        layout,
                        cell.b,
                        cell.hq,
                        cell.hkv,
                        cell.h_v,
                        sq,
                        skv,
                        cell.d,
                        cell.dtype,
                        cell.mask,
                        cell.window,
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    req = ra.request_for_cell(cell, tensors(cell), scale=cell.d**-0.5)
                    req = dataclasses.replace(req, num_cus=FULL_CUS[args.arch])
                    code, _detail, plan = H.engine_verdict(req, args.arch)
                    verdicts[code] += 1
                    if plan is None:
                        continue
                    graph = GC.normalize(H.to_hipdnn_graph(req))
                    back = H.from_hipdnn_graph(graph, num_cus=FULL_CUS[args.arch])
                    if H.engine_verdict(back, args.arch)[0] != "OK":
                        verdicts["roundtrip_declined"] += 1
                        continue
                    name = f"c{len(index):04d}_{cell.id}_{layout}_s{sq}x{skv}_b{cell.b}"
                    name = "".join(
                        ch if ch.isalnum() or ch in "-_" else "_" for ch in name
                    )
                    (out / "json" / f"{name}.json").write_text(
                        json.dumps(graph), encoding="utf-8"
                    )
                    index.append(
                        {
                            "name": name,
                            "cell": cell.id,
                            "facets": f"{layout}/{cell.mask}/{cell.dtype}",
                        }
                    )
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(len(index), "graphs; verdicts", dict(verdicts))
    print(dict(collections.Counter(e["facets"] for e in index)))


if __name__ == "__main__":
    main()
