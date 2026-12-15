"""Keep compact weight-scale descriptor limits synchronized with the eight-byte K-slice advance.

The compact rewrite retained a 16-byte expanded-scale window while changing each K-slice advance to eight bytes. A final 16-byte prefetch therefore crossed the end of the last compact scale row. Retain the full remaining scale row at initialization, subtract the local Stream-K offset, and shrink/saturate the descriptor with every base advance. No required scale byte is removed.
"""
from pathlib import Path
import json,re,hashlib
import hazscan
W=Path('/workspace');p=W/'specs/chain-manifest.json';rows=json.loads(p.read_text());audit=[]
for r in rows:
 for v in r['variants']:
  if v.get('not_remeasured'):continue
  src=Path(v['spec'].split('=',1)[1].split(':')[1])
  if str(src)=='prod' or src.suffix!='.s':continue
  s=src.read_text()
  if 'compact-bound: remaining' in s:continue
  if not re.search(r's_add_u32 s\[sgprSrdMXSA\], s\[sgprSrdMXSA\], 8\b',s):continue
  if not re.search(r's_add_u32 s\[sgprSrdMXSA\+2\], s88, 16\b',s):continue
  before=hashlib.sha256(s.encode()).hexdigest();assert before==v['sha256'],(v['label'],before,v['sha256'])
  s,n0=re.subn(r's_add_u32 s\[sgprSrdMXSA\+2\], s88, 16\b','s_add_u32 s[sgprSrdMXSA+2], s88, s[sgprStrideMXSA0I] // compact-bound: remaining scale row',s)
  s,n1=re.subn(r'(s_mul_i32 s88, s\[sgprStreamKLocalStart\], 8[^\n]*\n)',r'\1s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], s88 // compact-bound: local K offset\n',s)
  pat=r'(s_add_u32 s\[sgprSrdMXSA\], s\[sgprSrdMXSA\], 8[^\n]*\n\s*s_addc_u32 s\[sgprSrdMXSA\+1\], s\[sgprSrdMXSA\+1\], 0[^\n]*\n)'
  s,n2=re.subn(pat,r'\1s_sub_u32 s[sgprSrdMXSA+2], s[sgprSrdMXSA+2], 8 // compact-bound: follows base\ns_cselect_b32 s[sgprSrdMXSA+2], 0, s[sgprSrdMXSA+2] // compact-bound: saturate borrow\n',s)
  assert n0 and n2,(v['label'],n0,n1,n2)
  dst=W/'kernels/bounds-fixed'/f"{r['shape']}-{v['label']}.s";dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.unscanned.s');tmp.write_text(s);fix=hazscan.fix(tmp,dst);assert not fix['remaining'];tmp.unlink()
  v['bounds_parent_spec']=v['spec'];v['bounds_parent_sha256']=before;v['bounds_fix']=dict(initializations=n0,local_offsets=n1,advances=n2,proof='The final eight-byte scale slice clips a 16-byte speculative load at the true buffer end; the following slice is unused',post_fix_hazards=fix)
  v['spec']=v['spec'].replace(str(src),str(dst));v['sha256']=hashlib.sha256(dst.read_bytes()).hexdigest();audit.append(dict(shape=r['shape'],label=v['label'],parent_source=str(src),parent_sha256=before,fixed_sha256=v['sha256'],fix=v['bounds_fix']));print('COMPACT_BOUNDS_FIXED',v['label'],n0,n1,n2,flush=True)
q=p.with_suffix('.bounds.tmp');q.write_text(json.dumps(rows,indent=2)+'\n');q.replace(p)
(W/'results/compact-bounds-fix.json').write_text(json.dumps(audit,indent=2)+'\n');print('COMPACT_BOUNDS_DONE',len(audit),flush=True)
