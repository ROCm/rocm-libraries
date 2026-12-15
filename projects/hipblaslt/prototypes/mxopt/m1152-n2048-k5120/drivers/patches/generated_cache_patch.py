"""Patch cache policy in a captured TensileLite ELF; verify each original ISA encoding."""
from pathlib import Path
import argparse,hashlib,json,os,re,struct,subprocess as sp
import hazscan
p=argparse.ArgumentParser();p.add_argument('capture');p.add_argument('out');p.add_argument('--policy',choices=['sc1','nt','sc1nt','loadnt','loadsc1','loadsc1nt'],required=True);p.add_argument('--input');a=p.parse_args()
c=Path(a.capture);meta=json.loads(next((c/'caps').glob('*/meta.json')).read_text());src=Path(a.input) if a.input else next((c/'co').glob('*.elf'));os.environ['HZ_SYM']=meta['name'];data=src.read_bytes();out=bytearray(data)
dis=hazscan.disassemble(src);ins,_=hazscan.parse(dis)
# ELF64 little-endian section addresses map objdump PCs to file offsets.
assert data[:6]==b'\x7fELF\x02\x01'
shoff=struct.unpack_from('<Q',data,40)[0];ents,n=struct.unpack_from('<HH',data,58)
sections=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*ents) for i in range(n)]
def offset(addr):
 s=next(s for s in sections if s[1]!=8 and s[3]<=addr<s[3]+s[5]);return s[4]+addr-s[3]
load=a.policy.startswith('load');hints=a.policy.removeprefix('load');hints={'sc1':'sc1','nt':'nt','sc1nt':'sc1 nt'}[hints]
selected=[i for i in ins if (i['op'].startswith(('buffer_load','global_load')) and 'lds' not in i['mods'] and not i['op'].startswith('global_load_lds') if load else i['op'].startswith(('buffer_store','global_store')))]
assert selected
pairs={}
for i in selected:
 old=i['text'];new=re.sub(r'\s+(?:sc0|sc1|nt)\b','',old)+' '+hints;pairs[old]=new
texts=list(dict.fromkeys([t for pair in pairs.items() for t in pair]));assembly='.text\n'+''.join(t+'\n' for t in texts)
r=sp.run([hazscan.LLVM+'/llvm-mc','-triple=amdgcn-amd-amdhsa','-mcpu=gfx950','-show-encoding'],input=assembly,text=True,capture_output=True,check=False)
if r.returncode:raise RuntimeError(r.stderr[:6000])
enc=[bytes(int(x.strip(),16) for x in m.split(',')) for m in re.findall(r'encoding: \[([^]]+)\]',r.stdout)];assert len(enc)==len(texts)
encoding=dict(zip(texts,enc));patches=[]
for i in selected:
 old=i['text'];new=pairs[old];b=encoding[old];q=encoding[new];o=offset(i['addr']);assert data[o:o+len(b)]==b,(i, data[o:o+len(b)].hex(),b.hex());assert len(b)==len(q)
 out[o:o+len(q)]=q;patches.append(dict(addr=i['addr'],offset=o,old=old,new=new,before=b.hex(),after=q.hex()))
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out)
before=hazscan.scan(src);after=hazscan.scan(path)
def signatures(d):return [(h['addr'],h['need'],h['producer']) for h in d['hits']]
assert signatures(before)==signatures(after),'cache policy unexpectedly changed dependencies'
assert before['pk']==after['pk'] and before['warnings']==after['warnings']
changed={i for i,(x,y) in enumerate(zip(data,out)) if x!=y};allowed={o for q in patches for o in range(q['offset'],q['offset']+len(bytes.fromhex(q['before'])))};assert changed<=allowed
record=dict(parent=str(src),parent_sha256=hashlib.sha256(data).hexdigest(),output=str(path),output_sha256=hashlib.sha256(out).hexdigest(),kernel=meta['name'],policy=a.policy,patches=patches,changed_bytes=len(changed),unchanged_sections=[dict(type=s[1],addr=s[3],bytes=s[5]) for s in sections if s[1]!=8 and not any(s[4]<=o<s[4]+s[5] for o in changed)],hazard_justification='Same producer/consumer dependencies and wait states at the same addresses as the shipped full-CI generated kernel.',hazards_before=before,hazards_after=after)
path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n');print('GENERATED_PATCH',a.policy,len(patches),'sites',len(changed),'bytes',record['output_sha256'])
