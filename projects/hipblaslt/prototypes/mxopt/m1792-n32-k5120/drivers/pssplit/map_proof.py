# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Enumerate the raw workgroup-to-XCD tile map encoded in the N32 hook."""
from pathlib import Path
import json
proof=[]
for m in [1152,1792]:
 tiles=m//32
 for splits in [4,5]:
  old_grid=tiles*splits;grid=((tiles+7)//8*8)*splits
  def slot(raw):
   if splits==4:return (((raw>>5)*8+(raw&7))*4+((raw>>3)&3))
   local=raw>>3;return ((local//5*8+(raw&7))*5+local%5)
  owners={};slots=[];padding=[]
  for raw in range(grid):
   logical=slot(raw)
   if logical>=tiles*splits:padding.append(raw);continue
   slots.append(logical);owners.setdefault(logical//splits,set()).add(raw&7)
  assert sorted(slots)==list(range(tiles*splits));assert all(len(v)==1 for v in owners.values())
  oldowners={}
  for raw in range(old_grid):
   logical=(raw&7)*(old_grid//8)+(raw>>3)
   oldowners.setdefault(logical//splits,set()).add(raw&7)
  shared=[t for t,xcds in oldowners.items() if len(xcds)>1]
  proof.append(dict(M=m,N=32,K=5120,splits=splits,old_grid=old_grid,grid=grid,padding_workgroups=len(padding),one_owner_per_tile=True,exact_slot_coverage=True,historical_native_xcc8_cross_xcd_tiles=shared,predecessor_xcc=1 if splits==4 else 8,predecessor_xcc1_cross_xcd_tiles=list(range(tiles)) if splits==4 else None,owner={str(t):list(x)[0] for t,x in owners.items()}))
print(json.dumps(proof,indent=2))
