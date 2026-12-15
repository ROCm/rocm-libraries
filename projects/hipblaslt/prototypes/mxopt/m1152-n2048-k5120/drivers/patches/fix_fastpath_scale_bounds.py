"""Clip speculative scale loads at each row's actual end, retaining all consumed scale bytes."""
from pathlib import Path
import re,json,hashlib
import hazscan
W=Path('/workspace');p=W/'specs/chain-manifest.json';rs=json.loads(p.read_text());audit=[]
for r in rs:
 if r['id']!='case6-128_1280_4096':continue
 for v in r['variants']:
  if v.get('not_remeasured'):continue
  src=Path(v['spec'].split(':')[1])
  if src.suffix!='.s':continue
  s=src.read_text()
  if 'm4096n128 fast path:' not in s or 'fastpath-bound:' in s:continue
  old=hashlib.sha256(src.read_bytes()).hexdigest();assert old==v['sha256']
  # The raw scale row has K=1280 bytes; compact scales have K/32=40 bytes.
  s,n=re.subn(r's_mov_b32 s82, 1024\b','s_mov_b32 s82, 1280 // fastpath-bound: entire remaining raw scale row',s)
  counts={}
  for lo,hi,bound in [(80,81,82),(84,85,86)]:
   pat=rf'(s_add_u32 s{lo}, s{lo}, (\d+)[^\n]*\n\s*s_addc_u32 s{hi}, s{hi}, 0[^\n]*\n)'
   def change(m):
    step=m[2];return m[1]+f's_sub_u32 s{bound}, s{bound}, {step} // fastpath-bound: follows scale base\ns_cselect_b32 s{bound}, 0, s{bound} // fastpath-bound: saturate at row end\n'
   s,c=re.subn(pat,change,s);counts[str(bound)]=c
  if not any(counts.values()) and n==0:continue  # compact prefill uses only fixed bounded immediate offsets
  if n:assert counts['82'],(v['label'],counts)
  if not counts['82']:assert 's_mov_b32 s82, 40' in s  # fixed compact SRD already clips immediate-offset loads
  dst=W/'kernels/bounds-fixed'/f"{r['shape']}-{v['label']}.s";dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.unscanned.s');tmp.write_text(s);h=hazscan.fix(tmp,dst);assert not h['remaining'];tmp.unlink()
  v['fastpath_bounds_parent_spec']=v['spec'];v['fastpath_bounds_parent_sha256']=old;v['spec']=v['spec'].replace(str(src),str(dst));v['sha256']=hashlib.sha256(dst.read_bytes()).hexdigest()
  v['fastpath_bounds_fix']=dict(raw_row_initializations=n,descriptor_advances=counts,post_fix_hazards=h,proof='Raw SW rows span1280bytes (compact40), SX token tiles span2560bytes. Shrink each descriptor by exactly its base advance and saturate; redundant speculative lanes and final unused prefetch become zero instead of crossing the allocation end.')
  audit.append(dict(label=v['label'],parent_sha256=old,fixed_sha256=v['sha256'],fix=v['fastpath_bounds_fix']))
q=p.with_suffix('.fastbounds.tmp');q.write_text(json.dumps(rs,indent=2)+'\n');q.replace(p);(W/'results/m4096n128-fastpath-scale-bounds-fix.json').write_text(json.dumps(audit,indent=2)+'\n');print('FASTPATH_SCALE_BOUNDS_FIXED',len(audit))
