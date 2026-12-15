"""Reproduce a recorded generated-kernel byte patch from its SHA-verified parent ELF."""
from pathlib import Path
import argparse,hashlib,json,struct
p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('audit');p.add_argument('output');a=p.parse_args();d=json.loads(Path(a.audit).read_text());data=Path(a.parent).read_bytes();assert hashlib.sha256(data).hexdigest()==d['parent_sha256'];out=bytearray(data)
shoff=struct.unpack_from('<Q',data,40)[0];ents,n=struct.unpack_from('<HH',data,58);ss=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*ents) for i in range(n)]
def offset(addr):
 s=next(s for s in ss if s[1]!=8 and s[3]<=addr<s[3]+s[5]);return s[4]+addr-s[3]
for q in d.get('patches',d.get('groups',[])):
 o=q.get('offset',offset(q['addr']));b=bytes.fromhex(q['before']);after=bytes.fromhex(q['after']);assert data[o:o+len(b)]==b;assert len(b)==len(after);out[o:o+len(after)]=after
assert hashlib.sha256(out).hexdigest()==d['output_sha256'];path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out);print('REPRODUCED',path,d['output_sha256'])
