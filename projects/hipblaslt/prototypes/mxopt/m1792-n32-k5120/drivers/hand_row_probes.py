from pathlib import Path
import re,json,hashlib,subprocess as sp
W=Path(__file__).resolve().parent;D=W/'hand-costs';records=[]
for M in [1792]:
 h=json.loads((W/f'specs/hand-m{M}.json').read_text())
 def original(i):return (W.parent/'kernels/hand'/Path(h[i+1]['kernel_path']).name).read_text()
 def add(label,text,row,description):
  p=D/f'm{M}-{label}.s';p.write_text(text);sp.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o',str(p.with_suffix('.o'))],check=True);sp.run(['/opt/rocm/llvm/bin/ld.lld','-shared',str(p.with_suffix('.o')),'-o',str(p.with_suffix('.hsaco'))],check=True)
  records.append(dict(M=M,label='cost-row-'+label,path=str(p.relative_to(W)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),row=row,description=description))
 # Apply the generated trim's exact map and split-index changes to the hand predecessor.
 for both in [False,True]:
  t=original(4);a=t.index('/* Map persistent tile index to wg0/1/2 */');b=t.index('v_cmp_eq_f32 vcc, s[sgprAlpha]',a);native=t[a:b]
  guards=''.join(f's_cmp_eq_u32 s[sgpr{name}], {size}\ns_cbranch_scc0 label_ProbeMapGeneric\n' for name,size in [('SizeI',M),('SizeJ',32),('SizeL',5120),('NumWorkGroups0',M//32),('NumWorkGroups1',1),('SizesFree+2',1)])+'s_and_b32 s39, s[sgprWGM], 65535\ns_cmp_eq_u32 s39, 1\ns_cbranch_scc0 label_ProbeMapGeneric\n'
  exact=guards+'s_mov_b32 s[sgprWorkGroup0], s38\ns_mov_b32 s[sgprWorkGroup1], 0\ns_mov_b32 s[sgprWorkGroup2], 0\ns_branch label_ProbeMapDone\nlabel_ProbeMapGeneric:\n'+native+'label_ProbeMapDone:\n';t=t[:a]+exact+t[b:]
  if both:
   for prefix in ['TE','TL']:
    a=t.index('s_mov_b32 s75, 0',t.index('label_'+prefix+'_Split:'));b=t.index('label_'+prefix+'_SIdxDone:',a)+len('label_'+prefix+'_SIdxDone:\n');t=t[:a]+'s_mul_i32 s75, s[sgprStreamKLocalStart], 0xcccd\ns_lshr_b32 s75, s75, 18\n'+t[b:]
  add('predecessor-map'+('-split-index' if both else ''),t,4,'Apply only the generated trim exact tile map'+(' and exact division-by-five split index' if both else '')+' to the untouched hand predecessor; native setup, loop and reduction remain.')
 # Split early address issue from the closed FP prologue. Instructions stay identical.
 t=original(5);a=t.index('/* FP light hoist:');b=t.index('s_waitcnt lgkmcnt(0) // FP: kernargs',a);body=t[a:b];t=t[:a]+t[b:];p=t.index('\n',a)+1;t=t[:p]+body+t[p:];add('fast-late-maps',t,5,'Move the existing FP address setup after the kernarg wait; all instructions and the closed setup remain.')
 # Separate the closed setup bypass from entry issue timing in the trim row.
 t=original(5);mark='s_mov_b32 s2, s13 // FP g: WG id';assert t.count(mark)==1;t=t.replace(mark,'s_branch label_FP_Fallback // probe: retain native predecessor setup\n'+mark,1);add('fast-native-setup',t,5,'Disable only the closed FP prologue and use its original guarded native fallback; unchanged loop and epilogue. Isolates the bundled native setup bypass in hand prologue-trim.')
 # The rolled ring's full-drain waits defeat its three-stage lookahead.
 for row,prefix in [(6,'ring'),(9,'register')]:
  t=original(row);a=t.index('/* ===== pipeline hack: ring3');b=t.index('label_SKKOriginalRing:',a);block=t[a:b]
  def frontier(m):
   at=m.start();labels=re.findall(r'^label_[^\n]+:',block[:at],re.M);last=labels[-1] if labels else ''
   if 'first half' in m[0]:v=36
   elif row==6:v=36 if 'PP_Main' in last else 18 if 'PP_D2' in last else 0
   else:v=36 if re.search('DTV_M[0-3]:',last) else 18 if re.search('_D3:',last) else 0
   return m[0].replace('vmcnt(0)',f'vmcnt({v})')
  block=re.sub(r's_waitcnt vmcnt\(0\) // native (?:first|next) half available',frontier,block);add(prefix+'-lookahead-frontiers',t[:a]+block+t[b:],row,'Replace only full-drain first/next-half waits with exact younger-copy frontiers: steady36, drain18/0. Same rolled loop, requests, LR addresses and arithmetic.')
 # Match the generated rolled owner's entry lookahead while retaining every steady full drain.
 for row,prefix in [(6,'ring'),(9,'register')]:
  t=original(row);a=t.index('/* ===== pipeline hack: ring3');b=t.index('label_SKKOriginalRing:',a);block=t[a:b];mark='s_waitcnt vmcnt(0) // native first half available';assert block.count(mark)==1;block=block.replace(mark,'s_waitcnt vmcnt(36) // native first half available',1);add(prefix+'-entry-frontier',t[:a]+block+t[b:],row,'Change only the initial full drain to vmcnt36; preserve every full-drain next-half wait and the complete rolled body. Matches generated entry lookahead before its conservative next-tile drains.')
 # The compatibility bridge preserves v1:19 through two adjacent identity copies.
 for row,prefix in [(6,'ring'),(9,'register')]:
  t=original(row);a=t.index('v_mov_b32 v87, v8' if row==6 else 'v_mov_b32 v189, v8');lines=t[a:].splitlines(True);assert all(x.startswith('v_mov_b32') for x in lines[:38]);b=a+sum(len(x) for x in lines[:38]);t=t[:a]+''.join(f'v_mov_b32 v{i+1}, v{i+8}\n' for i in range(19))+t[b:];add(prefix+'-no-bridge',t,row,'Replace nineteen temporary saves and nineteen shifted restores with nineteen ordered v1:19=v8:26 moves; retain the ABI shift, cached scalars, rolled body, conservative waits and arithmetic.')
 # The fast prologue converts FP addresses to native ABI, then the ring converts them back.
 for row,prefix in [(6,'ring'),(9,'register')]:
  t=original(row);cache=106 if row==6 else 208
  a=t.index('// rb1b: optimized prologue enters branch-default PRELOOP ABI');b=t.index('s_mov_b64 s[40:41], s[12:13]',a)
  direct=''.join(f'v_mov_b32 v{cache+i}, s{38+i}\n' for i in range(6))+f'v_mov_b32 v{cache+6}, s72\ns_mul_i32 s56, 16, s[sgprStrideA0I]\n'
  t=t[:a]+direct+t[b:];mark='s_branch label_FP_Join // FP: join at PRELOOP';assert t.count(mark)==1;t=t.replace(mark,'s_branch label_ProbeDirectRingJoin // probe: keep the live FP register ABI',1)
  a=t.index('v_mov_b32 v87, v8' if row==6 else 'v_mov_b32 v189, v8',t.index('label_FP_Join:'));lines=t[a:].splitlines(True);assert all(x.startswith('v_mov_b32') for x in lines[:38]);b=a+sum(len(x) for x in lines[:38]);t=t[:b]+'label_ProbeDirectRingJoin:\n'+t[b:]
  add(prefix+'-no-compatibility-roundtrip',t,row,'Retain the exact fast prologue FP address ABI and cache seven SGPR constants directly; bypass both nineteen-save/nineteen-restore conversions, preserving all native SRD remapping, conservative waits and compute. Native fallback retains its original bridge.')
 # Measure the entry frontier and both compatibility conversions together.
 for row,prefix in [(6,'ring'),(9,'register')]:
  t=(D/f'm{M}-{prefix}-no-compatibility-roundtrip.s').read_text();a=t.index('/* ===== pipeline hack: ring3');b=t.index('label_SKKOriginalRing:',a);block=t[a:b];mark='s_waitcnt vmcnt(0) // native first half available';assert block.count(mark)==1;block=block.replace(mark,'s_waitcnt vmcnt(36) // native first half available',1);add(prefix+'-entry-frontier-no-roundtrip',t[:a]+block+t[b:],row,'Combined exact initial-lookahead and removal of both compatibility conversions, retaining steady full drains, native SRD remapping and every compute/store operation; interaction measured directly.')
 # Apply the predecessor's full-drain waits to the fixed successor, isolating frontier changes.
 t=original(10);a=t.index('label_UNB_M32Fixed:');block=t[a:];block=re.sub(r's_waitcnt vmcnt\((36|18)\) // (?:K tile 0 landed|native next half available)',lambda m:m[0].replace('vmcnt('+m[1]+')','vmcnt(0)'),block);add('unroll-full-drain-frontiers',t[:a]+block,10,'Fixed loop retains the predecessor full-drain first/next-half waits; isolates changed VMEM frontier mechanism from unrolling.')
 # Keep the predecessor FP/native setup and feed its live resources to the exact fixed compute.
 t=original(10);a=t.index('label_FP_Join:')+len('label_FP_Join:\n');b=t.index('s_branch label_UNB_M32Fixed',a)+len('s_branch label_UNB_M32Fixed\n');t=t[:a]+'s_branch label_UNB_M32Fixed\n'+t[b:];a=t.index('label_UNB_M32Fixed:')+len('label_UNB_M32Fixed:\n');b=t.index('/* W0 ->',a);prefix=t[a:b]
 adapter=''.join(f's_mov_b64 s[{dest}:{dest+1}], s[{src}:{src+1}]\ns_mov_b64 s[{dest+2}:{dest+3}], s[{src+2}:{src+3}]\n' for dest,src in [(92,80),(88,76),(84,72),(80,40)])
 adapter+=''.join(f'v_readfirstlane_b32 s{38+i}, v{1+i}\n' for i in range(6))+'s_sub_u32 s0, s0, 16\ns_subb_u32 s1, s1, 0\ns_mov_b32 s4, s7\nv_readfirstlane_b32 s5, v5\ns_mov_b32 s6, s16\ns_mov_b32 s7, s17\ns_mov_b32 s8, s18\ns_mov_b32 s9, s19\nv_readfirstlane_b32 s16, v7\ns_lshr_b32 s17, s16, 2\ns_and_b32 s18, s16, 3\ns_mov_b32 s19, 81920\ns_mov_b32 s45, 0\n'
 adapter+=''.join(f'v_mov_b32 v{dest}, v{src}\n' for dest,src in [(7,14),(8,15),(9,16),(11,18),(13,20),(14,21),(16,23),(17,24)])+'v_and_b32 v95, 63, v0\nv_lshlrev_b32 v1, 4, v95\nv_lshlrev_b32 v94, 4, v95\n'
 partner_start=prefix.index('v_mov_b32 v93, v95');partner_end=prefix.index('s_waitcnt lgkmcnt(0) // kernargs',partner_start);adapter+=prefix[partner_start:partner_end]
 adapter+='s_load_dwordx8 s[64:71], s[0:1], 176\ns_load_dword s73, s[0:1], 224\ns_waitcnt lgkmcnt(0)\n';start=prefix.index('s_mov_b32 s74, 1.0');end=prefix.index('s_mul_i32 s20, s18, 1280',start);adapter+=prefix[start:end]
 add('unroll-native-setup',t[:a]+adapter+t[b:],10,'Keep the predecessor FP/native prologue, reuse its exact four SRDs and eight operand addresses via an explicit ABI adapter, then execute the unchanged fixed five-tile compute and epilogue. Isolates unrolling/frontiers from the hand row bundled second closed setup.')
 # Remove the FP-to-native conversion from the native-setup fixed-loop diagnostic.
 t=(D/f'm{M}-unroll-native-setup.s').read_text();a=t.index('// rb1b: optimized prologue enters branch-default PRELOOP ABI');b=t.index('s_mov_b64 s[40:41], s[12:13]',a)
  # Its explicit adapter reads the retained scalar cache and already-live FP operand maps.
 direct=''.join(f'v_mov_b32 v{208+i}, s{38+i}\n' for i in range(6))+'v_mov_b32 v214, s72\n';t=t[:a]+direct+t[b:]
 a=t.index('label_UNB_M32Fixed:');b=t.index('/* W0 ->',a);block=t[a:b]
 for i in range(6):block=block.replace(f'v_readfirstlane_b32 s{38+i}, v{1+i}\n',f'v_readfirstlane_b32 s{38+i}, v{208+i}\n')
 block=block.replace('v_readfirstlane_b32 s5, v5\n','v_readfirstlane_b32 s5, v212\n').replace('v_readfirstlane_b32 s16, v7\n','v_readfirstlane_b32 s16, v214\n')
 for dest,src in [(7,14),(8,15),(9,16),(11,18),(13,20),(14,21),(16,23),(17,24)]:block=block.replace(f'v_mov_b32 v{dest}, v{src}\n','')
 add('unroll-native-setup-no-bridge',t[:a]+block+t[b:],10,'Native-setup fixed-loop probe retains its original FP operand maps and directly caches scalar arguments, removing the prologue FP-to-native conversion and eight adapter address moves; fixed compute and reducer unchanged.')
 # Split the redundant FP prologue/ABI bridge from entry placement in the fixed hand row.
 t=original(10);a=t.index('label_UNB_M32Fixed:');b=t.index('label_ASM_End:',a);block=t[a+len('label_UNB_M32Fixed:\n'):b];block=block.replace('v_readfirstlane_b32 s16, v7 // port: reuse branch cached XCD-mapped rank', 's_lshr_b32 s16, s5, 3\ns_and_b32 s17, s13, 7\ns_mul_i32 s16, s17, s16\ns_lshr_b32 s17, s13, 3\ns_add_u32 s16, s16, s17 // probe: preload ABI XCD rank');block=block.replace('s_load_dwordx8 s[64:71], s[0:1], 176','s_load_dword s23, s[0:1], 44\ns_load_dwordx16 s[24:39], s[0:1], 48\ns_load_dwordx16 s[40:55], s[0:1], 112\ns_load_dwordx8 s[64:71], s[0:1], 176');t=t[:a]+t[b:];key='label_Preload_Offset_Start:\n';assert t.count(key)==1;t=t.replace(key,key+block,1);t=t.replace('s_branch label_UNB_M32Fixed','s_branch label_Preload_Offset_Start');add('unroll-early-entry',t,10,'Place the exact existing fixed closed kernel at the preload entry, bypassing duplicated FP prologue and ABI bridge; fixed compute/store body unchanged, with equivalent preload ABI loads and XCD mapping replacing cached predecessor values.')
 # Reintroduce the original native post-loop setup already bypassed by the appended hand fixed path.
 for row,prefix in [(11,'specialized'),(12,'direct')]:
  source=original(row);a=source.index('label_SkipTailLoopL:');end=re.search(r'^label_Load_Bias_End(?:_\d+)?:',source[a:],re.M);assert end;b=a+end.end()+1;block=source[a:b]
  labels=set(re.findall(r'\blabel_\w+',block));defined=set(re.findall(r'^(label_\w+):',block,re.M));block=re.sub(r'\blabel_\w+',lambda m:'label_Probe_'+m[0] if m[0] in defined else 'label_Probe_StageReturn',block)
  # The generated packed-reducer owner skips null bias/vector-scale staging.
  bias=re.search(r'^(label_Probe_label_Load_Biasf32_0(?:_\d+)?):',block,re.M);assert bias
  target='label_Probe_'+re.search(r'^(label_Load_Bias_End(?:_\d+)?):',source[a:b],re.M)[1]
  block=block[:bias.start()]+f's_branch {target} // probe: packed owner skips null bias/vector staging\n'+block[bias.start():]
  save=''.join(f'v_mov_b32 v{100+i}, s{i}\n' for i in range(102))
  adapter=''.join(f'v_mov_b32 v{208+i}, s{38+i}\n' for i in range(6))+'v_mov_b32 v214, s16\ns_mov_b32 s2, s17\ns_mov_b32 s3, 0\ns_mov_b32 s4, 0\ns_mov_b32 s5, 0\ns_mov_b32 s10, 0\ns_mov_b32 s16, s6\ns_mov_b32 s17, s7\ns_mov_b32 s18, s8\ns_mov_b32 s19, s9\ns_add_u32 s0, s0, 16\ns_addc_u32 s1, s1, 0\n'
  restore='s_waitcnt vmcnt(0)\ns_waitcnt lgkmcnt(0)\ns_nop 0\n'+''.join(f'v_readfirstlane_b32 s{i}, v{100+i}\n' for i in range(102))
  mark='/* original epilogue domain guards' if row==11 else 's_nop 7 // MFMA results -> accvgpr reads';assert source.count(mark)==1
  for full in [False,True]:
   injected=save+adapter+(block+'label_Probe_StageReturn:\n' if full else '')+restore
   pos=source.index(mark);add(prefix+('-native-postloop' if full else '-postloop-copy-control'),source[:pos]+injected+source[pos:],row,'Reintroduce the original hand native post-loop metadata/SRD/coordinate/scalar setup before its existing closed reducer, with exact SGPR snapshots and native ABI adaptation; null bias staging skipped like generated owner.' if full else 'Same SGPR snapshots and native ABI adaptation as native-postloop probe, without the copied setup; control measures preservation overhead.')
 # Match the generated owner's asynchronous beta capture and store eligibility.
 for row,prefix in [(11,'specialized'),(12,'direct')]:
  for full in [False,True]:
   name=f'm{M}-{prefix}-'+('native-postloop' if full else 'postloop-copy-control')+'.s'
   source=(D/name).read_text()
   mark='v_mov_b32 v100, s0\n';assert source.count(mark)==1;source=source.replace(mark,'v_mov_b32 v250, v96\n'+mark,1)
   mark='v_readfirstlane_b32 s101, v201\n';assert source.count(mark)==1;source=source.replace(mark,mark+'v_mov_b32 v96, v250\n',1)
   if full:
    mark='label_Probe_label_SkipTailLoopL:\n';assert source.count(mark)==1
    early='v_mov_b32 v96, 1\ns_and_b32 s98, s5, 255\ns_cmp_eq_u32 s98, 2\ns_cbranch_scc1 label_ProbeBetaReady\ns_load_dword s99, s[0:1], 116\nlabel_ProbeBetaReady:\n'
    source=source.replace(mark,early+mark,1)
    mark='s_waitcnt lgkmcnt(0)                               // wait for 52 bytes of kern args.\n';assert source.count(mark)>=1
    late='s_and_b32 s98, s5, 255\ns_cmp_eq_u32 s98, 2\ns_cbranch_scc1 label_ProbeBetaCaptured\n'+''.join(f's_or_b32 s99, s99, s{i}\n' for i in [78,79,76,77,84])+'v_mov_b32 v96, s99\nlabel_ProbeBetaCaptured:\n'
    source=source.replace(mark,mark+late,1)
    mark='s_branch label_Probe_label_Load_Bias_End_2 // probe: packed owner skips null bias/vector staging\n';assert source.count(mark)==1
    guard=''.join(f's_cmp_eq_u32 s[sgpr{name}], {size}\ns_cbranch_scc0 label_ProbeStageGuardDone\n' for name,size in [('SizeI',M),('SizeJ',32),('SizeL',5120)])+f'v_readfirstlane_b32 s98, v212\ns_cmp_eq_u32 s98, {M//32*4}\ns_cbranch_scc0 label_ProbeStageGuardDone\nv_readfirstlane_b32 s98, v213\ns_cmp_eq_u32 s98, {M//32}\ns_cbranch_scc0 label_ProbeStageGuardDone\nv_readfirstlane_b32 s98, v96\ns_cmp_eq_u32 s98, 0\ns_cbranch_scc1 label_ProbeStageGuardDone\nlabel_ProbeStageGuardDone:\n'
    source=source.replace(mark,guard+mark,1)
   add(prefix+('-native-postloop-eligibility' if full else '-postloop-eligibility-copy-control'),source,row,'Native post-loop setup plus generated beta capture and shape/store eligibility guards; scratch SGPRs and v96 preserved.' if full else 'Matched eligibility control: identical SGPR snapshots, ABI adaptation and v96 preservation, with setup and capture omitted.')
 # Measure the fixed native setup and copied native post-loop work together.
 for full in [False,True]:
  suffix='native-postloop-eligibility' if full else 'postloop-eligibility-copy-control'
  source=(D/f'm{M}-specialized-{suffix}.s').read_text();a=source.index('v_mov_b32 v250, v96\n');b=source.index('v_mov_b32 v96, v250\n',a)+len('v_mov_b32 v96, v250\n');injected=source[a:b]
  source=(D/f'm{M}-unroll-native-setup.s').read_text();mark='/* original epilogue domain guards';assert source.count(mark)==1;pos=source.index(mark)
  add('unroll-native-setup-'+suffix,source[:pos]+injected+source[pos:],10,'Joint native fixed setup and native post-loop/capture work, using the same exact snapshot/control as specialized native-postloop; compute and reducer unchanged.' if full else 'Matched native fixed setup control for post-loop snapshots, native ABI adaptation and v96 preservation; setup/capture omitted.')
 # Move the direct row's early resource setup back to its predecessor location.
 t=original(12);a=t.index('s_lshl_b32 s20, s16, 12');b=t.index('/* W0 ->',a);resource=t[a:b];t=t[:a]+t[b:];p=t.index('s_nop 7 // MFMA results -> accvgpr reads');t=t[:p]+resource+t[p:];add('direct-late-resources',t,12,'Move the same workspace/flag/D descriptor and output-coordinate instructions from entry to reducer; domain guard removal remains.')
(W/'specs/hand-row-probes.json').write_text(json.dumps(records,indent=2)+'\n');print('HAND_ROW_PROBES',len(records))
