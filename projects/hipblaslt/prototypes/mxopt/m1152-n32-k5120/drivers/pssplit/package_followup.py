# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Package the consolidated N32 colocation chains with fresh GPU5 evidence."""
from pathlib import Path
import copy,gzip,hashlib,json,statistics as st,subprocess as sp,shutil,sys
W=Path(__file__).resolve().parents[1];CO=W/'checkout';BASE='mxopt-v18';PREFIX='projects/hipblaslt/prototypes/mxopt/'
CASES=sys.argv[1:] or ['m1152-n32-k5120','m1792-n32-k5120']
def read(p):return json.loads(p.read_text())
def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def compress(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(gzip.compress(d,mtime=0))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a):return sp.check_output(['git','-C',str(CO),*a],text=True).strip()
measurement_head=git('rev-parse','HEAD');head=read(W/'results/source-identity.json')['durable_source_revision'];source_tree=git('rev-parse','HEAD:projects/hipblaslt/tensilelite');commits={}
for line in git('log','--format=%H %s','9e4b647c6c8..HEAD').splitlines():
 h,subject=line.split(' ',1)
 if subject.startswith('mxopt ') and ':' in subject:commits[subject.split(':',1)[0][6:]]=h
metadata=read(W/'specs/followup1-migrated.json');generations=read(W/'results/candidate-generation.json');gen={(r['case'],r['label'],r['mode']):r for r in generations}
identity=dict(accepted_rows=480,new_rows=0,all_other_accepted_outputs_identical=all(r['sha256']==r['original_sha256'] for r in generations if r['case'] not in CASES),all_off_rows=480,all_off_distinct=read(W/'results/all-off-identity.json')['distinct_configs'],all_off_identical=True,prefix_rows=sum(q['rows'] for q in read(W/'results/prefix-identity.json')),prefix_checks_pass=True,source_tree=source_tree)
all_shapes=[]
for case in CASES:
 C=CO/PREFIX/case;E=C/'drivers/pssplit';shutil.rmtree(E,ignore_errors=True);E.mkdir();
 for pattern in ['splitk-xcd-colocation-plsin*.s','padded-xcd-map-plsin*.s']:
  for p in (C/'kernels/generated').glob(pattern):p.unlink()
 original=json.loads(sp.check_output(['git','-C',str(CO),'show',BASE+':'+PREFIX+case+'/results.json']))
 old=original['shapes'][0];d=copy.deepcopy(original);s=copy.deepcopy(old);M,N,K=[s[k] for k in ['M','N','K']]
 current=read(W/'remote-results'/f'{case}-paired-summary.json');manifest=read(W/'remote-specs'/f'run-{case}.json')[0]
 assert current['orders']==3;assert current['gpu']==5
 runs=[read(W/'remote-results'/f'{case}-std-r{i}.json') for i in (1,2,3)]
 assert all(set(r['timing'])==set(runs[0]['timing']) for r in runs)
 for i in (1,2,3):
  gate=read(W/'remote-results'/f'{case}-std-r{i}.gate.json');assert gate['pass_'] and max(gate['all_kernel_drift'].values())<=.02
  for suffix in ['.json','.gate.json']:
   p=W/'remote-results'/f'{case}-std-r{i}{suffix}';compress(E/'raw'/(p.name+'.gz'),p.read_bytes())
 for p in (W/'remote-results').glob(case+'-std-r*-discard*.json'):
  compress(E/'raw/rejected'/(p.name+'.gz'),p.read_bytes());n=p.stem.rsplit('discard',1)[1];q=p.with_name(p.name.split('-discard',1)[0]+'-attempt'+n+'.gate.json');compress(E/'raw/rejected'/(q.name+'.gz'),q.read_bytes())
 compress(E/'historical-v17-results.json.gz',json.dumps(original,indent=2).encode()+b'\n')
 for n in ['source-identity.json','v18-base-identity.json','candidate-generation.json','all-off-identity.json','prefix-identity.json','prefix-source-commits.json','map-proof.json','scope-only-proof.json']:
  compress(E/(n+'.gz'),(W/'results'/n).read_bytes())
 for p in (W/'remote-results/validation').glob(case+'-*'):
  if p.suffix=='.json':compress(E/'validation'/(p.name+'.gz'),p.read_bytes())
 for p in (W/'remote-results').glob(case+'-*summary.json'):shutil.copy(p,E/p.name)
 for p in (W/'results').glob(case+'-*-scope-only.diff'):shutil.copy(p,E/p.name)
 hazards=read(W/'remote-results/hazards/summary.json');hazards=[r for r in hazards if r['case']==case]
 compress(E/'hazards-all-rows.json.gz',json.dumps(hazards,indent=2).encode()+b'\n')
 changed=[r for r in hazards if r['label'] in ['splitk-xcd-colocation','partial-store-scope']];assert len(changed)==4 and all(r['scan']['sites']==0 and r['scan']['pk_f32_invalid_opsel']==0 for r in changed)
 dump(E/'new-rows-hazards.json',changed)
 if (W/'remote-results'/f'{case}-calls.json').exists():shutil.copy(W/'remote-results'/f'{case}-calls.json',E/'calls.json')
 for n in ['rt.py','fixture.py','launch_bridge.py','env.sh']:shutil.copy(W/'patches'/n,E/n)
 for n in ['lab.py','replay.py']:shutil.copy(W/'asmlab/scripts'/n,E/n)
 for n in ['generate_accepted.py','full.py','gpu_common.py','followup_run.py','followup_cpu.py','hazscan.py','hazards.py','map_proof.py','package_followup.py','verify_followup.py','report_followup.py','count_calls.py']:shutil.copy(W/'drivers'/n,E/n)
 dump(E/'specs/accepted.json',[r for r in metadata if r['case']==case]);dump(E/'manifest.json',manifest);dump(E/'paired-summary.json',current)
 for n in ['cleanup.json','resource.json','container-inspect.json','develop-full-ci-install-audit.json','exact-python-install.json','aiter-source-check.json','torch-smoke.json','aiter-smoke.json']:
  p=W/'remote-results'/n
  if p.exists():compress(E/'runtime'/(n+'.gz'),p.read_bytes())
 template=[]
 for r in old['rows']:
  if r['label']=='splitk-xcd-colocation':continue
  if r['label']=='partial-store-scope':
   new=copy.deepcopy(r);new.update(label='splitk-xcd-colocation',opt='splitk-xcd-colocation',variant='n32',params={},description=('Pad 36 output tiles to 40 eight-XCD owners (160 workgroups), keep all four splits of a tile on one XCD, and exit the 16 idle workgroups before weight reads.' if M==1152 else 'Interleave 56 whole output tiles across eight XCD owners; keep all four splits of each tile together. The 224-workgroup grid needs no padding.'))
   new['mxopts'].remove('partial-store-scope.n32');new['mxopts'].append('splitk-xcd-colocation.n32');new['hand_us']=None;new['hand_kernel']=None;new['hand_kernel_sha256']=None;new['hand_historical_us']=None;new['description']='Set native WorkGroupMappingXCC=8 and use the explicit whole-tile N32 owner map'+(' with 40 padded tiles / 160 workgroups' if M==1152 else ' with 56 tiles / 224 workgroups')+' (required by partial-store-scope).';template.append(new)
  r=copy.deepcopy(r)
  if 'partial-store-scope.n32' in r['mxopts']:r['mxopts'].insert(r['mxopts'].index('partial-store-scope.n32'),'splitk-xcd-colocation.n32')
  if r['label']=='partial-store-scope':r['description']='Use plain temporal partial stores, device-scope arrival atomic and temporal flag reset after the explicit eight-XCD tile-owner proof.'
  
  template.append(r)
 rows_by={};noise=[]
 for mode in [1,0]:
  rows=[]
  for i,t in enumerate(template):
   r=copy.deepcopy(t)
   if i==0:
    if mode==0:r.update(kernel=t['kernel_plsin0'],kernel_sha256=t['kernel_plsin0_sha256'],median_us=t['plsin0_us'],per_order_us=t.get('plsin0_per_order_us',[]))
    rows.append(r);continue
   label=r['label'];timing_label=next(v['label'] for v in manifest['variants'] if v.get('row_label')==label and v.get('mode')==mode);previous=('old_tuned_v17_p'+str(mode) if i==1 else rows[-1]['timing_label'])
   times=[q['timing'][timing_label]['median_us'] for q in runs];prev=[q['timing'][previous]['median_us'] for q in runs];fly=[q['timing']['flydsl']['median_us'] for q in runs];diff=[a-b for a,b in zip(times,prev)];noise.append(max(diff)-min(diff))
   record=gen[(case,label,mode)];config=next(q['config'] for q in metadata if (q['case'],q['label'],q['mode'])==(case,label,mode))
   path=PREFIX+case+'/kernels/generated/'+label+'-plsin'+str(mode)+'.s';url='https://github.com/rkayaith/rocm-libraries/blob/{TAG}/'+path
   shutil.copy(W/'generation/followup1'/f'{case}--{label}--plsin{mode}.s',CO/path)
   assert sha(CO/path)==record['sha256']
   r.update(kernel=url,kernel_sha256=record['sha256'],config=copy.deepcopy(config),mxopts=config['MxOpts'],median_us=st.median(times),per_order_us=times,delta_prev_us=st.median(diff),delta_prev_pct=100*st.median((a-b)/b for a,b in zip(times,prev)),delta_prev_spread_us=max(diff)-min(diff),delta_flydsl_us=st.median(a-b for a,b in zip(times,fly)),paired_run_id=case+'-gpu5-20261215-three-orders',timing_label=timing_label,paired_previous_label=previous,validation_status='fresh strict FP32 every slot, 20-repeat determinism, 300 stress, wrong-scale negative, head/tail guards; both PLSIN modes')
   if label=='splitk-xcd-colocation':
    r['kernel_plsin0']='https://github.com/rkayaith/rocm-libraries/blob/{TAG}/'+PREFIX+case+'/kernels/generated/splitk-xcd-colocation-plsin0.s';r['kernel_plsin0_sha256']=gen[(case,label,0)]['sha256']
   for k in list(r):
    if k.startswith('historical_v16_previous_comparison') or k.startswith('hand_gap') or k.startswith('plsin0_hand') or k in ['hand_per_order_us','row_fidelity']:r.pop(k)
   r['delta_prev_kind']='paired difference in the complete three-order set';r['delta_prev_timing_sources']={'previous':case+'-gpu5-20261215-three-orders','current':case+'-gpu5-20261215-three-orders'}
   r['hand_timing_provenance']='Historical mxopt-v17 data; no fresh hand timing. Generated XCC1 entry/preload rows were regenerated; hand values are retained as historical references. The consolidated colocation row has no separate hand timing.'
   rows.append(r)
  rows_by[str(mode)]=rows
 max_noise=max([current['duplicate_noise_us'],*noise,*[v['paired_delta_spread_us'] for v in current['variants'].values()]])
 for mode,rows in rows_by.items():
  for i,r in enumerate(rows[1:],1):
   r['plsin0_us']=rows_by['0'][i]['median_us'];r['plsin0_per_order_us']=rows_by['0'][i]['per_order_us']
   if r['delta_prev_us']<=max_noise and r['label']!='splitk-xcd-colocation':r['required_by']=None;r['required_by_evidence']=None;continue
   pre_us=st.median(q['timing'][r['paired_previous_label']]['median_us'] for q in runs)
   owner='partial-store-scope' if r['label']=='splitk-xcd-colocation' else 'k-loop-unroll' if r['label']=='lds-ring' else r.get('required_by')
   later=next((q for q in rows[i+1:] if q['opt']==owner),None) if owner else None
   if later is not None and r['label']!='splitk-xcd-colocation' and later['median_us']>=pre_us:later=None
   if later is None:later=next((q for q in rows[i+1:] if q['opt'] and q['median_us']<pre_us),None)
   if later:
    r['required_by']=later['opt'];prevlabel=r['paired_previous_label'];a=[q['timing'][later['timing_label']]['median_us'] for q in runs];b=[q['timing'][prevlabel]['median_us'] for q in runs]
    r['required_by_evidence']=f'Retained prerequisite in this generated chain for {later["opt"]}; paired later-row minus pre-step row {st.median(x-y for x,y in zip(a,b)):+.6f} us across the same three orders. The explicit colocation gate is required by the N32 scoped-store hook.' if r['label']=='splitk-xcd-colocation' else f'Accepted chain prerequisite for {later["opt"]}; paired later-row minus pre-step row {st.median(x-y for x,y in zip(a,b)):+.6f} us across the same three orders.'
 s['rows_by_plsin']=rows_by;s['rows']=rows_by['1'];s.update(physical_gpu=5,hardware=read(W/'remote-results/resource.json'),flydsl_us=current['variants']['flydsl']['median_us'],noise_us=max_noise,window_method='One complete three-process paired set, rotated orders, all rows in both PLSIN modes plus FlyDSL and exact tuned controls; 30 event samples, four forward/reverse passes.',slots=manifest['slots'],rotation_mib=runs[0]['slot_check']['base_p1']['rotation_MiB'],power_w_max=current['max_power_w'],software=runs[0]['software'],flydsl_config=runs[0]['flydsl_config'],final_paired_gap_us=rows_by['1'][-1]['delta_flydsl_us'],preferred_mode=1,validation=current['validation'],timing_provenance=dict(run_id=case+'-gpu5-20261215-three-orders',host='smci355-ccs-aus-m13-29.cs-aus.dcgpu',physical_gpu=5,logical_gpu=0,orders=3,default_and_tuned='Historical mxopt-v17 values preserved; exact tuned kernels also measured as paired controls for the base transition.',historical_file='drivers/pssplit/historical-v17-results.json.gz',raw_directory='drivers/pssplit/raw'))
 for k in ['review1','instruction_costs','final_parity','hand_reference_note','sacrificial_paired_gap_us','scalar_scale_validation','max_kernel_drift_pct','drift_rejected_orders','timing_sources','tuned_timing_noise_us']:s.pop(k,None)
 d.update(agent='pssplit',mxopt_base_tag=BASE,source_candidate=head,measurement_checkout_revision=measurement_head,source_tree=source_tree,source_dirty=False,squashed_candidate='mxopt-pssplit-squashed (resolve branch tip; source tree '+source_tree+')',shapes=[s],proposals=[],affected_chains=[dict(case_study=case,accepted_kernel_bytes_changed=True,new_rows=0,new_kernels=0,rows_retimed='entire chain from base onward in both modes',paired_orders=3)],validation=dict(cpu=identity,gpu=current['validation'],new_rows_hazard_sites=0),all_off_identical=True,accepted_outputs_identical=False)
 for h in d['hacks']:
  h['squashed_sha']=commits[h['opt']]
  if h['opt']=='specialized-prologue':h.update(followup_lines_added=1,followup_lines_removed=1,followup_reason='Respect configured XCC1 for N32 entry guards and mapping; all other shapes and accepted XCC8 paths unchanged.')
  if h['opt']=='kernarg-preload-loads':h.update(followup_lines_added=4,followup_lines_removed=3,followup_reason='Use configured XCC count for the existing N32 early-weight map; the explicit eight-XCD colocation map is unchanged.')
 newhack=dict(opt='splitk-xcd-colocation',variant='n32',module='projects/hipblaslt/tensilelite/tensilelite/Components/Subtile/mxopt/splitk_xcd_colocation.py',squashed_sha=commits['splitk-xcd-colocation'],lines_added=34,lines_removed=9,hook_sites=['mxopt/common.py:common_n32_splitk_grid','mxopt/specialized_prologue.py:specialized_prologue_splitk128_entry','mxopt/kernarg_preload_loads.py:kernarg_preload_loads_n32_weights'],gate='MxOpts includes splitk-xcd-colocation.n32, descriptor M in {1152,1792}, N=32 and eight XCDs',used_by=CASES,module_loc_before=0,module_loc_after=24)
 d['hacks'].append(newhack)
 partial=next(h for h in d['hacks'] if h['opt']=='partial-store-scope');partial.update(lines_added=6,lines_removed=13,module_loc_after=24,gate='partial-store-scope.n32 requires splitk-xcd-colocation.n32 for the explicit owner proof; other variants unchanged')
 d['commits']=[dict(sha=commits['specialized-prologue'],subject=git('log','-1','--format=%s',commits['specialized-prologue']),opt='specialized-prologue',kind='fixup'),dict(sha=commits['kernarg-preload-loads'],subject=git('log','-1','--format=%s',commits['kernarg-preload-loads']),opt='kernarg-preload-loads',kind='fixup'),dict(sha=commits['splitk-xcd-colocation'],subject=git('log','-1','--format=%s',commits['splitk-xcd-colocation']),opt='splitk-xcd-colocation',kind='new'),dict(sha=commits['partial-store-scope'],subject=git('log','-1','--format=%s',commits['partial-store-scope']),opt='partial-store-scope',kind='fixup')]
 d['artifact_commit_resolution']='Only this case-study result commit is rewritten; source identity and historical values are preserved under drivers/pssplit.'
 dump(C/'results.json',d)
 # Maintain the pre-existing generator consumer's row spec.
 p=C/'drivers/specs/rows.json'
 if p.exists():
  rows=json.loads(sp.check_output(['git','-C',str(CO),'show',BASE+':'+str(p.relative_to(CO))]));out=[];later=False
  for q in rows:
   if q['label']=='tuned':q['params']=copy.deepcopy(s['rows'][0]['config'])
   if q['label']=='splitk-xcd-colocation':continue
   if q['label']=='partial-store-scope':
    later=True
    new=copy.deepcopy(q);new['label']='splitk-xcd-colocation';new['mxopts'].remove('partial-store-scope.n32');new['mxopts'].append('splitk-xcd-colocation.n32');new['params']={'WorkGroupMappingXCC':8};out.append(new)
   if 'partial-store-scope.n32' in q['mxopts']:q['mxopts'].insert(q['mxopts'].index('partial-store-scope.n32'),'splitk-xcd-colocation.n32')
   for mx in q.get('mxopts_by_m',{}).values():
    if 'partial-store-scope.n32' in mx:mx.insert(mx.index('partial-store-scope.n32'),'splitk-xcd-colocation.n32')
   if q['label']!='tuned':q['params']['WorkGroupMappingXCC']=8 if later else 1
   out.append(q)
  dump(p,out)
 text=[f'Separated the N32 split-K owner map from partial-store scope for hipBLASLt descriptor M={M}, N=32, K=5120. PyTorch X=[32,5120], W=[{M},5120], Y=[32,{M}]. Source tree `{source_tree}`; source revision `{head}`; base `{BASE}`. All other accepted kernels stay byte-identical; rows before colocation use native XCC1, and this case has one colocation row in each PLSIN mode.',
 'The `splitk-xcd-colocation` row sets native WorkGroupMappingXCC=8 and enables `splitk-xcd-colocation.n32` (required by partial-store-scope); `partial-store-scope` then changes only the four partial-store cache/scope suffixes, the arrival atomic suffix, and the temporal flag reset suffix. Their assembly diff contains exactly six modifier-only instruction changes in each mode. The earlier parameter-only XCC8 row is removed; prologue-trim through kernarg-preload-loads use XCC1.',
 ('For M=1152, 36 output tiles do not divide evenly across eight XCDs. The old 144-workgroup transpose assigns 18 contiguous logical split slots to each XCD and splits some four-peer tiles across XCD boundaries. The explicit map pads to 40 tiles / 160 workgroups, computes tile=8*(raw>>5)+(raw&7), split=(raw>>3)&3, and exits 16 padding workgroups before early weight reads. All four peers of a tile now have raw&7 equal to tile&7. Plain partial stores require that shared owner.' if M==1152 else 'For M=1792, 56 tiles already divide evenly across eight XCDs, so the grid stays 224 workgroups. The new map interleaves whole-tile owners instead of assigning seven contiguous tiles per XCD. Both maps already keep four peers together; no physical padding is needed here for coherence. The scope hook conservatively requires the explicit map gate for both shapes.'),
 'The scoped row uses plain temporal partial stores, a device-scope arrival (`sc0`) and a temporal reset. It leaves all arithmetic, address calculations, instruction ordering, waits and launch geometry unchanged from the map-only row. Five-way splitting later extends the same owner map to five peers and uses 200 workgroups for M=1152; its accepted kernel remains byte-identical.',
 f'All base-and-later rows in both PLSIN modes and FlyDSL come from one paired set of three rotated process orders on physical GPU 5, host smci355-ccs-aus-m13-29.cs-aus.dcgpu. {manifest["slots"]} distinct slots rotate more than 400 MiB. Each order uses 30 event samples and four forward/reverse passes; maximum power {current["max_power_w"]:.1f} W. Paired noise spread is {max_noise:.6f} us. Default ({old["default_us"]:.6f} us) and tuned row values stay exactly as in mxopt-v17; fresh tuned controls provide the paired base transition.',
 f'Fresh FlyDSL: {s["flydsl_us"]:.6f} us. Final PLSIN1: {rows_by["1"][-1]["median_us"]:.6f} us; paired final minus FlyDSL {rows_by["1"][-1]["delta_flydsl_us"]:+.6f} us.',
 '| Row | PLSIN1 us | Paired delta previous us | Paired delta FlyDSL us | PLSIN0 us |', '| --- | ---: | ---: | ---: | ---: |']
 for i,r in enumerate(rows_by['1']):text.append(f'| [{r["label"]}]({r["kernel"]})'+(' (historical)' if i==0 else '')+f' | {r["median_us"]:.6f} | {r["delta_prev_us"]:+.6f} | {r["delta_flydsl_us"]:+.6f} | '+(f'{rows_by["0"][i]["median_us"]:.6f}' if rows_by['0'][i]['median_us'] is not None else 'not timed historically')+' |')
 text+=['Every freshly validated chain row passes strict FP32 on every slot, 20-repeat bitwise determinism, 300 stress launches, wrong-scale negatives and head/tail guard probes in both modes. Both colocation kernels and both separated scope kernels have zero static hazard sites. All-path scans of inherited tuned/base fallback code retain the historical sites; all other accepted case kernels stay byte-identical. All-off output matches mxopt-v18 for 480 row/mode records; see the all-off identity record for distinct configuration count. All four modified hack prefixes reproduce their selected rows exactly.',
 'Reproduction evidence is in `drivers/pssplit/`: exact generator configs, source identity/diff, map enumeration, modifier-only diffs, fresh validation, complete raw paired orders and gates, plus compressed historical v17 results. Existing generator consumers in `drivers/specs/rows.json` include the consolidated colocation row. Set `PSSPLIT_GENERATION_ROOT` to the absolute `drivers/pssplit` directory, then run `generate_accepted.py <source-root> <run-name> on` with the pinned develop generator venv; compare recorded SHA256s with `kernels/generated/`.']
 (C/'RESULTS.md').write_text('\n\n'.join(text[:6])+'\n\n'+'\n'.join(text[6:6+2+len(rows_by['1'])])+ '\n\n'+'\n\n'.join(text[6+2+len(rows_by['1']):])+'\n')
 (E/'README.md').write_text('Fresh GPU5 validation and whole-chain timing evidence for the separated map and scope rows. The historical default/tuned values are display-only baselines; the raw paired orders include exact tuned controls. Native ROCm libraries come from the complete SHA256-verified develop CI attempt-2 prefix at /opt/rocm. Generator output is created from source hooks; no assembly is patched. The generic generator script uses specs/accepted.json and writes generation/<run-name>/.\n')
 all_shapes.append(s)
 size=sum(p.stat().st_size for p in C.rglob('*') if p.is_file());largest=max(p.stat().st_size for p in C.rglob('*') if p.is_file());assert size<100*2**20 and largest<10*2**20,(case,size,largest);print('PACKAGED',case,size,largest)
summary=dict(agent='pssplit',commits=d['commits'],mxopt_base_tag=BASE,squashed_candidate='mxopt-pssplit-squashed',shapes=all_shapes,hacks=[h for h in d['hacks'] if h['opt'] in ['specialized-prologue','kernarg-preload-loads','splitk-xcd-colocation','partial-store-scope']],proposals=[],affected_chains=[dict(case_study=c,accepted_kernel_bytes_changed=True) for c in CASES],validation=identity,all_off_identical=True,accepted_outputs_identical=False)
dump(W/'results.json',summary)
