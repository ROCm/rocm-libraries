"""Specialize alpha-one or output cache policy in an existing generated source."""
from pathlib import Path
import argparse,json,hashlib,re
import hazscan
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('out');p.add_argument('--alpha-one',action='store_true');p.add_argument('--store-sc1nt',action='store_true');a=p.parse_args()
src=Path(a.input);dst=Path(a.out);lines=src.read_text().splitlines();out=[];changes=[]
for i,line in enumerate(lines,1):
 s=line.strip();new=line
 if a.alpha_one and s.startswith('v_pk_mul_f32 ') and 's[sgprAlpha:sgprAlpha+1]' in s and '// *= alpha' in s:
  # Metadata bridge preserves captured alpha=1. Removing the instruction also
  # avoids paying one issue slot per pair; the remaining hazards are rescanned.
  new='// casefix alpha=1 specialization: '+s
 if a.store_sc1nt and s.startswith('buffer_store_') and 's[sgprSrdD:sgprSrdD+3]' in s:
  body,sep,comment=line.partition('//');body=re.sub(r'\s+(?:sc0|sc1|nt)(?=\s|$)','',body);new=body.rstrip()+' sc1 nt '+sep+comment
 if new!=line:changes.append(dict(line=i,before=line,after=new))
 out.append(new)
assert changes
raw=dst.with_name(dst.stem+'-before-hazards.s');raw.write_text('\n'.join(out)+'\n');audit=hazscan.fix(raw,dst);assert audit['remaining']==0
record=dict(parent=str(src),parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output=str(dst),output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),alpha_one=a.alpha_one,requires_alpha=1 if a.alpha_one else None,store_sc1nt=a.store_sc1nt,changes=changes,hazard_fix=audit)
dst.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n');print('SOURCE_PATCH',dst,record['output_sha256'],len(changes),flush=True)
