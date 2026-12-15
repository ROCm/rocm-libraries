"""Restore source-guarded WGM and explicitly associated historical launch captures; source bytes stay unchanged."""
from pathlib import Path
import json,re,hashlib
W=Path('/workspace');p=W/'specs/chain-manifest.json';rows=json.loads(p.read_text());fix=[]
caps={'case6-128_1280_4096':'/prototypes/round7/m4096n128/results/cap/ga2d256n4','case7-32_2048_5120':'/prototypes/round7/s5120/results/cap/w2n4'}
for r in rows:
 if r['id'] not in caps:continue
 cap=Path(caps[r['id']]);meta=next((cap/'caps').glob('*/meta.json'));ka=meta.with_name('kernarg.bin');assert cap.is_dir()
 for v in r['variants']:
  if v.get('not_remeasured'):continue
  parts=v['spec'].split(':');code=Path(parts[1])
  if code.suffix!='.s':continue
  src=code.read_bytes();s=src.decode();m=re.search(r's_xor_b32\s+s\d+,\s*s4,\s*(0x[0-9a-fA-F]+)',s)
  if not m or int(parts[3],0)==int(m[1],0):continue
  assert int(m[1],0)==0x40010001
  assert re.search(r's_xor_b32\s+s\d+,\s*s4,\s*0x40010001',s)
  old=v['spec'];parts[3]=m[1];extra=parts[4] if len(parts)>4 else ''
  assert 'cap=' not in extra
  parts=parts[:4]+[extra+(',' if extra else '')+'cap='+str(cap)]
  v['spec']=':'.join(parts)
  fix.append(dict(label=v['label'],before=old,after=v['spec'],source_sha256=hashlib.sha256(src).hexdigest(),captured_meta_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),captured_kernarg_sha256=hashlib.sha256(ka.read_bytes()).hexdigest(),required_wgm_word=m[1]))
tmp=p.with_suffix('.captureargs.tmp');tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(p)
(W/'results/s5120-source-capture-arguments-fix.json').write_text(json.dumps(fix,indent=2)+'\n');print('SOURCE_CAPTURE_ARGUMENTS_FIXED',len(fix))
