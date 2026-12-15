# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build shape-specific paired manifests for generated and matching hand rows."""
from pathlib import Path
import hashlib
import json
import argparse
p=argparse.ArgumentParser();p.add_argument("--limit",type=int);a=p.parse_args()
W=Path(__file__).resolve().parents[1]
rows=json.loads((W/'specs/rows.json').read_text())
for m,gpu,slots in [(1152,6,70),(1792,7,45)]:
    hand=json.loads((W/f'specs/hand-m{m}.json').read_text())
    manifest=dict(shape=f'32_5120_{m}',M=m,N=32,K=5120,slots=slots,physical_gpu=gpu,id=f'convsk32-prefix-m{m}',orders=3,partial=True,variants=[dict(label='prod',spec='prod=plain:prod:0:0')])
    shape_rows=[dict(row,params={**row["params"],**row.get("params_by_m",{}).get(str(m),{})},mxopts=row.get("mxopts_by_m",{}).get(str(m),row["mxopts"])) for row in rows if not row.get("descriptors") or m in row["descriptors"]]
    for i,row in enumerate(shape_rows[:a.limit]):
        tiles=m//32
        tuned=i==0
        splits=5 if "five-way-split-k.n32" in row["mxopts"] else 4
        grid=tiles if tuned else tiles*splits
        if "partial-store-scope.n32" in row["mxopts"]:grid=(tiles+7)//8*8*splits
        mapping=0x40080001 if row["params"].get("WorkGroupMappingXCC")==8 else 0x40010001
        layout="p" if "AIHPBLAS-5998-preshuffle.n32" in row["mxopts"] else "plain"
        for mode in [1,0]:
            label=f'g{i}'+('_off' if mode==0 else '')
            p=W/'generated'/f'm{m}'/f'{row["label"]}-plsin{mode}.s'
            spec=f'{label}={layout}:/workspace/generated/m{m}/{p.name}:{grid}:{mapping}:sk={m}/32/5120/32/32/{512 if tuned else 256}/{1 if tuned else 0}/{grid},block=64,info0=0'
            manifest['variants'].append(dict(label=label,spec=spec,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        old=hand[-1] if row["label"]=="wide-output-store" else hand[i+1]
        source=W/'reference-hand'/Path(old['kernel_path']).name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==old['source_sha256']
        tail=old['launch_spec'].split('=',1)[1].replace('/workspace/kernels/','/workspace/reference-hand/')
        manifest['variants'].append(dict(label=f'h{i}',spec=f'h{i}='+tail,sha256=old['source_sha256']))
    (W/f'specs/prefix-m{m}-manifest.json').write_text(json.dumps([manifest],indent=2)+'\n')
