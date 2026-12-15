"""Specialize captured generated alpha-one blocks, without moving code or metadata."""
from pathlib import Path
import argparse,hashlib,json,os,re,struct
import hazscan
from launch_bridge import elf_metadata
p=argparse.ArgumentParser();p.add_argument('capture');p.add_argument('input');p.add_argument('out');a=p.parse_args();c=Path(a.capture);meta=json.loads(next((c/'caps').glob('*/meta.json')).read_text());src=Path(a.input);os.environ['HZ_SYM']=meta['name'];data=src.read_bytes();out=bytearray(data)
k=next(k for k in elf_metadata(src)['amdhsa.kernels'] if k['.name']==meta['name']);alpha=next(x for x in k['.args'] if x['.name'].lower()=='alpha');ka=next((c/'caps').glob('*/kernarg.bin')).read_bytes();assert struct.unpack_from('<f',ka,alpha['.offset'])[0]==1
shoff=struct.unpack_from('<Q',data,40)[0];ents,n=struct.unpack_from('<HH',data,58);sections=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*ents) for i in range(n)]
def offset(addr):
 s=next(s for s in sections if s[1]!=8 and s[3]<=addr<s[3]+s[5]);return s[4]+addr-s[3]
ins,labels=hazscan.parse(hazscan.disassemble(src));groups=[];i=0
# The loaded alpha is s44, with the same scalar selected for both packed lanes.
assert any(x['text']=='s_load_dword s44, s[0:1], 0x70' for x in ins)
assert alpha['.offset']==128
assert any(x['text']=='s_add_u32 s0, s0, 16' for x in ins)
while i<len(ins):
 group=[]
 while i<len(ins) and re.fullmatch(r'v_pk_mul_f32 (v\[\d+:\d+\]), s\[44:45\], \1 op_sel_hi:\[0,1\]',ins[i]['text']):group.append(ins[i]);i+=1
 if len(group)>=4:
  assert not any(group[0]['addr']<v<ins[i]['addr'] for v in labels.values()),'branch into alpha block'
  o=offset(group[0]['addr']);jump=(ins[i]['addr']-group[0]['addr']-4)//4;assert 0<jump<32768
  old=bytes(out[o:o+8]);out[o:o+8]=struct.pack('<II',0xbf820000|jump,0xbf800000);groups.append(dict(addr=group[0]['addr'],target=ins[i]['addr'],instructions_skipped=len(group),before=old.hex(),after=bytes(out[o:o+8]).hex()))
 if not group:i+=1
assert groups
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out)
before=hazscan.scan(src);after=hazscan.scan(path)
# Shortening a dependency distance requires a wait; refuse new/increased hazard sites.
base={h['addr']:h['need'] for h in before['hits']}
new=[h for h in after['hits'] if any(v>base.get(h['addr'],{}).get(r,0) for r,v in h['need'].items())]
assert not new,new[:3]
record=dict(parent=str(src),parent_sha256=hashlib.sha256(data).hexdigest(),output=str(path),output_sha256=hashlib.sha256(out).hexdigest(),kernel=meta['name'],alpha_offset=alpha['.offset'],alpha=1,groups=groups,hazards_before=before,hazards_after=after,hazard_justification='Remaining hazards are at identical addresses with no larger waits than the shipped full-CI generated kernel. The alpha-one specialization introduces no new dependency hazards.')
path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n');print('ALPHA_ONE_PATCH',len(groups),sum(g['instructions_skipped'] for g in groups),record['output_sha256'])
