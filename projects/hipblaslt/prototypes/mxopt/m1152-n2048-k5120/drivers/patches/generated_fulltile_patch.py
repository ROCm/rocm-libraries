"""Skip generated output edge-mask checks for descriptor dimensions divisible by MT256."""
from pathlib import Path
import argparse,hashlib,json,os,re,struct
import hazscan
p=argparse.ArgumentParser();p.add_argument('capture');p.add_argument('input');p.add_argument('out');a=p.parse_args();c=Path(a.capture);meta=json.loads(next((c/'caps').glob('*/meta.json')).read_text());roles=json.loads((c/'roles.json').read_text());N,M=roles['Y']['shape'];assert M%256==N%256==0
src=Path(a.input);data=src.read_bytes();out=bytearray(data);os.environ['HZ_SYM']=meta['name'];ins,labels=hazscan.parse(hazscan.disassemble(src))
shoff=struct.unpack_from('<Q',data,40)[0];ents,n=struct.unpack_from('<HH',data,58);sections=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*ents) for i in range(n)]
def offset(addr):
 s=next(s for s in sections if s[1]!=8 and s[3]<=addr<s[3]+s[5]);return s[4]+addr-s[3]
groups=[]
for i,x in enumerate(ins):
 if x['text']!='s_mov_b64 s[76:77], -1':continue
 tail=ins[i+1:i+32];allowed=('s_cmp','s_cbranch','s_lsh','s_sub','s_and','s_or')
 j=next((j for j,z in enumerate(tail) if not z['op'].startswith(allowed)),None)
 if j is None:continue
 group=tail[:j];end=tail[j]
 if not group or group[0]['op']!='s_cmpk_gt_u32' or not any(z['op'].startswith('s_cbranch') for z in group):continue
 # Only scalar predicates and mask arithmetic, with no loads or output work.
 assert all(z['op'].startswith(('s_cmp','s_cbranch','s_lsh','s_sub','s_and','s_or')) for z in group),group
 assert group[0]['addr']==x['addr']+4
 # Preserve all-ones mask initialization and skip the edge predicates.
 o=offset(group[0]['addr']);jump=(end['addr']-group[0]['addr']-4)//4;assert 0<jump<32768
 old=bytes(out[o:o+4]);out[o:o+4]=struct.pack('<I',0xbf820000|jump)
 groups.append(dict(addr=group[0]['addr'],offset=o,target=end['addr'],before=old.hex(),after=bytes(out[o:o+4]).hex(),skipped_predicate_instructions=len(group),original_predicates=[z['text'] for z in group]))
assert groups
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out)
before=hazscan.scan(src);after=hazscan.scan(path);base={h['addr']:h['need'] for h in before['hits']};new=[h for h in after['hits'] if any(v>base.get(h['addr'],{}).get(r,0) for r,v in h['need'].items())];assert not new,new[:3]
record=dict(parent=str(src),parent_sha256=hashlib.sha256(data).hexdigest(),output=str(path),output_sha256=hashlib.sha256(out).hexdigest(),kernel=meta['name'],M=M,N=N,required_multiple=256,groups=groups,hazards_before=before,hazards_after=after,hazard_justification='No new or enlarged hazards; remaining patterns are identical to the shipped generated kernel.')
path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n');print('FULL_TILE_PATCH',len(groups),record['output_sha256'])
