from pathlib import Path
import json,hashlib,re,subprocess
w=Path(__file__).resolve().parents[1];m=json.loads((w/'review3develop.json').read_text())[0]
for tag,row,stem,bridge,region in [(251,6,'lookahead',239,231),(252,8,'ring_barrier',240,232),(253,5,'decoupled',241,233)]:
 h=next(v for v in m['variants'] if v['label']==f'h{row}');n=next(v for v in m['variants'] if v['label']==f'g{row}')
 hand=(w/'reference-hand'/h['spec'].split(':')[1].split('/')[-1]).read_text();native=(w/'develop-kernels'/f'{stem}-plsin1.s').read_text();mark='label_ASM_Start:';a=hand.index(mark);b=native.index(mark)
 body=native[b:];normalized=hand[:a]+body;assert normalized[normalized.index(mark):]==body
 out=w/f'handprobe{tag}-kernels';out.mkdir(exist_ok=True);vs=[m['variants'][0]];records=[]
 for k,source,text in [(0,None,normalized),(1,w/f'handprobe{bridge}-kernels/native-state-1.s',None),(2,w/f'handprobe{region}-kernels/edge-1.s',None)]:
  if text is None:text=source.read_text()
  p=out/f'calibrated-{k}.s';p.write_text(text);r=subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o','/tmp/conv2048-calibrate251.o'],capture_output=True,text=True);assert not r.returncode,r.stderr[-2000:]
  for letter,v in [('h',h),('n',n)]:
   label=f'{letter}{tag}{k}';q=v.copy();q.update(label=label,spec=label+'='+v['spec'].split('=',1)[1]);vs.append(q)
  label=f'g{tag}{k}';vs.append(dict(label=label,spec=label+'='+n['spec'].split('=',1)[1].replace(n['spec'].split(':')[1],'/workspace/'+str(p.relative_to(w))),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
  records.append(dict(label=label,parent=str(source.relative_to(w)) if source else None,description=['Metadata calibration: entire native executable body, including pre-Preload instructions, is byte-identical text to actual native source; only frozen hand ELF/kernel metadata retained. No dispatch/save/handoff added.','Actual native startup/main19 mapped into hand physical VGPRs, live W/scale terminal handoff and actual native terminal/store and all nine native edge workgroups.','Actual native startup/main19 mapped into hand physical VGPRs, original hand terminal/store and all nine native edge workgroups.'][k],native_body_sha256=hashlib.sha256(body.encode()).hexdigest() if k==0 else None,metadata_header_sha256=hashlib.sha256(hand[:a].encode()).hexdigest() if k==0 else None))
 d=m.copy();d.update(id=f'handprobe{tag}gpu3',variants=vs);(w/f'handprobe{tag}gpu3.json').write_text(json.dumps([d],indent=2)+'\n');(w/f'evidence/handprobe{tag}-source.json').write_text(json.dumps(records,indent=2)+'\n');print('COMPILED_CALIBRATION',tag,flush=True)
