from pathlib import Path
import re,json,hashlib,subprocess as sp
W=Path(__file__).resolve().parent;D=W/'hand-costs';records=json.loads((W/'specs/hand-row-probes.json').read_text())
def add(M,name,t,row,description):
 p=D/f'm{M}-{name}.s';p.write_text(t)
 sp.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o',str(p.with_suffix('.o'))],check=True)
 sp.run(['/opt/rocm/llvm/bin/ld.lld','-shared',str(p.with_suffix('.o')),'-o',str(p.with_suffix('.hsaco'))],check=True)
 records.append(dict(M=M,label='cost-row-'+name,path=str(p.relative_to(W)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),row=row,description=description))
for M in [1152]:
 for combined in [False,True]:
  t=(D/(f'm{M}-ring-'+('entry-frontier-no-roundtrip' if combined else 'entry-frontier')+'.s')).read_text()
  mark='s_waitcnt lgkmcnt(0) // current stage consumed before mapped refill\n';assert t.count(mark)==1;t=t.replace(mark,'',1)
  add(M,'ring-'+('entry-no-roundtrip' if combined else 'entry')+'-no-refill-wait',t,6,'Remove only the additional hand LDS drain before mapped refill; generator issues those refills after the first MFMA without a separate LDS drain. Retain every operand wait and next-tile full drain.')
  t=re.sub(r's_nop 7\ns_nop 7 // WAR: MFMA source reads before next LR overwrite\n(?=label_PP_D[012]:)', '',t)
  add(M,'ring-'+('entry-no-roundtrip' if combined else 'entry')+'-no-refill-wait-no-intertile-nops',t,6,'Also match generated omission of inter-tile two s_nop7 padding; retain final two s_nop7 and every operand wait.')
 for prefix,row in [('specialized',11),('unroll-native-setup',10)]:
  t=(D/f'm{M}-{prefix}-native-postloop-eligibility.s').read_text();mark='/* original epilogue domain guards, with addresses computed at entry */\ns_load_dwordx8 s[64:71], s[0:1], 176\ns_load_dword s73, s[0:1], 224\ns_waitcnt lgkmcnt(0)\n';assert t.count(mark)==1
  t=t.replace(mark,'/* original epilogue domain guards: consume identical entry-cached arguments after copied native setup */\n',1)
  add(M,prefix+'-native-postloop-eligibility-no-duplicate-loads',t,row,'Copied generated native setup has completed store arguments; omit the hand epilogue redundant reload of already cached64:71/73. Retain all original hand domain guards and arithmetic; matched snapshot control is unchanged.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES',len(records))
for M in [1152]:
 for combined in [False,True]:
  suffix='entry-no-roundtrip-no-refill-wait-no-intertile-nops' if combined else 'entry-frontier-no-roundtrip'
  t=(D/f'm{M}-ring-{suffix}.s').read_text();a=t.index('/* ===== pipeline hack: ring3');b=t.index('label_SKKOriginalRing:',a);block=t[a:b]
  pattern=r'v_and_b32 v228, 3, (v\d+)\nv_and_b32 v230, 0xfffffffc, \1\nds_read_b64 v\[224:225\], v230 offset:0 // native aligned MXSA group\nv_and_b32 v229, 3, (v\d+)\nv_and_b32 v231, 0xfffffffc, \2\nds_read_b64 v\[226:227\], v231 offset:0 // native aligned MXSB group'
  block,count=re.subn(pattern,lambda m:f'ds_read_b32 v224, {m[1]} offset:0 // probe: native aligned four-byte scale\nds_read_b32 v226, {m[2]} offset:0 // probe: native aligned four-byte scale',block);assert count==4,count
  block=block.replace('v_alignbyte_b32 v19, v225, v224, v228 // retain exact source scale byte window','v_mov_b32 v19, v224 // probe: aligned scale byte window').replace('v_alignbyte_b32 v85, v227, v226, v229 // retain exact source scale byte window','v_mov_b32 v85, v226 // probe: aligned scale byte window')
  add(M,'ring-'+suffix+'-native-scale-b32',t[:a]+block+t[b:],6,'Match generated native four-byte aligned scale LR rather than hand eight-byte LR plus alignment arithmetic; all scale offsets are lane*4 plus four-byte-aligned stage offsets. Preserve exact four-byte window and all operand waits.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES_WITH_SCALE',len(records))
for M in [1152]:
 name='ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32';t=(D/f'm{M}-{name}.s').read_text();a=t.index('label_PP_Main:');b=t.index('s_waitcnt lgkmcnt(0) // native current half1 operands',a);block=t[a:b];mfmas=re.findall(r'^v_mfma_scale[^\n]+\n',block,re.M);assert len(mfmas)==4
 first=block.index(mfmas[0]);second=block.index(mfmas[1]);ds=block[first+len(mfmas[0]):second];assert ds.count('ds_read_b128')==8
 refill=block[second+len(mfmas[1]):];refill=refill.replace(mfmas[2],'').replace(mfmas[3],'');chunks=re.findall(r'.*?^buffer_load[^\n]+\n',refill,re.M|re.S);assert len(chunks)==18
 suffix=refill[sum(map(len,chunks)):];part=block[:first]+mfmas[0]+ds;index=0
 for i,count in enumerate([5,5,4,4]):
  if i:part+=mfmas[i]
  part+=''.join(chunks[index:index+count]);index+=count
 part+=suffix
 add(M,name+'-generated-refill-spread',t[:a]+part+t[b:],6,'Redistribute the exact eighteen refill copies across four low-half MFMAs as generated 5/5/4/4, instead of hand 0/6/6/6; keep every M0 dependency slot, SRD update, LDS read and arithmetic operation. Combined probe matches entry wait, ABI, padding and native scale reads too.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES_WITH_REFILL',len(records))
for M in [1152]:
 name='ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread';t=(D/f'm{M}-{name}.s').read_text()
 a=t.index('/* LR Offset Calculation for Subtile Based Tiling */',t.index('// Allocating v[1, 2] for A GR'));b=t.index('// Computing GR Offset for MXSA',a);local=t[a:b];t=t[:a]+t[b:]
 a=t.index('/* LR Offset Calculation for Scale Tensors */',t.index('// Allocating v[1, 2] for A GR'));b=t.index('v_mov_b32 v106, s38',a);scales=t[a:b];t=t[:a]+t[b:]
 mark='label_PP_PrologueDone:\ns_mov_b32 s96, 0 // ring: read from stage 0\n';assert t.count(mark)==1;t=t.replace(mark,mark+local+scales,1)
 add(M,name+'-late-native-lr-maps',t,6,'Move the exact existing FP native operand/scale LR-coordinate calculation after the three initial copies and before vmcnt36, matching generated ring late native map placement and memory-latency overlap. No instructions added/removed; global GR maps, scalar caches and fallback remain unchanged on the exact path.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES_WITH_LATE_MAPS',len(records))
for M in [1152]:
 name='ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread';t=(D/f'm{M}-{name}.s').read_text()
 a=t.index('/* LR Offset Calculation for Scale Tensors */',t.index('// Allocating v[1, 2] for A GR'));b=t.index('v_mov_b32 v106, s38',a);scales=t[a:b];t=t[:a]+t[b:]
 mark='label_PP_PrologueDone:\ns_mov_b32 s96, 0 // ring: read from stage 0\n';assert t.count(mark)==1;t=t.replace(mark,mark+scales,1)
 add(M,name+'-late-native-scale-lr-maps',t,6,'Move only the exact native scale LR-coordinate calculation after three initial copies and before vmcnt36, matching generated ring placement. Keep operand A/B LR coordinates early as generated does; no instructions added/removed and all global GR maps/cache/arithmetic preserved.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES_WITH_SCALE_MAPS',len(records))
for M in [1152]:
 t=(D/f'm{M}-specialized-native-postloop-eligibility-no-duplicate-loads.s').read_text();mark='label_Probe_StageReturn:\n';assert t.count(mark)==1;t=t.replace(mark,mark+'v_mov_b32 v249, v96 // retain native captured store eligibility across the diagnostic snapshot\n',1)
 a=t.index('s_cmp_eq_u32 s45, 0',t.index('/* original epilogue domain guards: consume identical'));b=t.index('s_lshl_b32 s20, s16, 12',a)
 t=t[:a]+'v_readfirstlane_b32 s20, v249\ns_cmp_eq_u32 s20, 0\ns_cbranch_scc0 label_SP_Late // same captured eligibility used by generated reducer\n'+t[b:]
 add(M,'specialized-native-postloop-captured-guards',t,11,'Native post-loop/capture with exact generated captured-flag guard replacing the eleven original hand beta/activation/bias/stride guards; omit duplicate argument reload, retain all resource setup/compute, preserve the captured flag across snapshots. Removes legacy-guard double counting in direct-entry normalization.')
 t=(D/f'm{M}-specialized-postloop-eligibility-copy-control.s').read_text();mark='s_waitcnt vmcnt(0)\ns_waitcnt lgkmcnt(0)\ns_nop 0\nv_readfirstlane_b32 s0, v100';assert t.count(mark)==1;t=t.replace(mark,'v_mov_b32 v249, v96 // matched captured-flag preservation overhead\n'+mark,1)
 add(M,'specialized-captured-guard-copy-control',t,11,'Matched full SGPR/v96 snapshot, ABI adaptation and v249 flag copy for the captured-guard native post-loop probe, without copied metadata/capture; original hand guards remain as the baseline whose cost is being replaced.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('PROBES_WITH_CAPTURED_GUARDS',len(records))
