from pathlib import Path
import json,statistics as st
W=Path(__file__).resolve().parents[1]
records=json.loads((W/'specs/hand-row-probes.json').read_text())
result=[]
for M,G in [(1152,6),(1792,7)]:
 D=W/f'gpu{G}-results';manifest=json.loads((W/f'specs/prefix-m{M}-manifest.json').read_text())[0];tag=manifest['id']
 runs=[json.loads((D/f'{tag}-std-r{i}.json').read_text()) for i in [1,2,3]]
 times=lambda label:[r['timing'][label]['median_us'] for r in runs]
 paired=lambda a,b:[x-y for x,y in zip(times(a),times(b))]
 median=lambda a,b:st.median(paired(a,b))
 cost=lambda name,row:median('cost-row-'+name,f'h{row}')
 probes=[]
 for r in records:
  if r['M']!=M:continue
  if r['label'] not in runs[0]['timing']:continue
  probes.append(dict(**r,median_us=st.median(times(r['label'])),cost_per_order_us=paired(r['label'],f'h{r['row']}'),paired_cost_us=median(r['label'],f'h{r['row']}')))
 rows=[]
 for row,name in [(5,'prologue-trim'),(6,'lds-ring'),(10,'k-loop-unroll'),(11,'specialized-prologue'),(12,'direct-epilogue-entry')]:
  rows.append(dict(row=row,label=name,generated_step_per_order_us=paired(f'g{row}',f'g{row-1}'),hand_step_per_order_us=paired(f'h{row}',f'h{row-1}'),generated_paired_step_us=median(f'g{row}',f'g{row-1}'),hand_paired_step_us=median(f'h{row}',f'h{row-1}'),gap_us=median(f'g{row}',f'h{row}'),previous_gap_us=median(f'g{row-1}',f'h{row-1}'),hand_diff=f'evidence/review1/m{M}-{name}-hand.diff',generated_diff=f'evidence/review1/m{M}-{name}-generated.diff'))
 noise=max(.02,abs(median('sacL','sacR')),max(paired('sacL','sacR'))-min(paired('sacL','sacR')))
 residual=lambda x:dict(per_order_us=x,paired_median_us=st.median(x),spread_us=max(x)-min(x),within_002=abs(st.median(x))<=.02,comparison_noise_us=max(noise,max(x)-min(x)),within_measured_noise=abs(st.median(x))<=max(noise,max(x)-min(x)))
 checks={}
 checks['prologue_generated_mechanism']=residual([g-h for g,h in zip(paired('g5','g4'),paired('cost-row-predecessor-map-split-index','h4'))])
 if 'cost-row-predecessor-four-peer-context' in runs[0]['timing']:
  checks['prologue_generated_mechanism_four_peer_context']=residual([g-h for g,h in zip(paired('g5','g4'),paired('cost-row-predecessor-map-split-index-four-peer-context','cost-row-predecessor-four-peer-context'))])
 if 'cost-row-predecessor-four-peer-context-late-reducer' in runs[0]['timing']:
  checks['prologue_generated_mechanism_late_reducer_context']=residual([g-h for g,h in zip(paired('g5','g4'),paired('cost-row-predecessor-map-split-index-four-peer-context-late-reducer','cost-row-predecessor-four-peer-context-late-reducer'))])
 checks['ring_entry_and_bridge_split_incomplete']=residual([g-h for g,h in zip(paired('g6','g5'),paired('cost-row-ring-entry-frontier-no-roundtrip','h5'))])
 checks['specialized_without_bundled_second_setup']=residual([g-h for g,h in zip(paired('g11','g10'),paired('h11','cost-row-unroll-native-setup'))])
 # Both generated endpoints execute native post-loop/capture; the hand endpoints bypass it.
 # Use the already measured exact same copied block in each endpoint's entry context,
 # subtracting each matched preservation control before forming the row difference.
 checks['specialized_with_contextual_native_postloop']=residual([g-h-p+u for g,h,p,u in zip(paired('g11','g10'),paired('h11','cost-row-unroll-native-setup'),paired('cost-row-specialized-native-postloop-eligibility-no-duplicate-loads','cost-row-specialized-postloop-eligibility-copy-control'),paired('cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads','cost-row-unroll-native-setup-postloop-eligibility-copy-control'))])
 checks['specialized_with_contextual_native_postloop']['coefficients']={'g11':1,'g10':-1,'h11':-1,'cost-row-unroll-native-setup':1,'cost-row-specialized-native-postloop-eligibility-no-duplicate-loads':-1,'cost-row-specialized-postloop-eligibility-copy-control':1,'cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads':1,'cost-row-unroll-native-setup-postloop-eligibility-copy-control':-1}
 checks['specialized_with_contextual_native_postloop']['native_postloop_cost_specialized_per_order_us']=paired('cost-row-specialized-native-postloop-eligibility-no-duplicate-loads','cost-row-specialized-postloop-eligibility-copy-control')
 checks['specialized_with_contextual_native_postloop']['native_postloop_cost_unroll_per_order_us']=paired('cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads','cost-row-unroll-native-setup-postloop-eligibility-copy-control')
 checks['specialized_with_contextual_native_postloop']['note']='The exact copied native post-loop/capture block is identical at both endpoints; its measured interaction with entry setup differs. These full/control probes are part of the complete final8 validation and same three timed processes. The earlier normalization assumes equal contextual cost and remains retained, including its M1792 failure.'
 checks['direct_native_postloop_and_capture_with_duplicate_hand_loads']=residual([g-h+p for g,h,p in zip(paired('g12','g11'),paired('h12','h11'),paired('cost-row-specialized-native-postloop-eligibility','cost-row-specialized-postloop-eligibility-copy-control'))])
 checks['direct_native_postloop_setup_only']=residual([g-h+p for g,h,p in zip(paired('g12','g11'),paired('h12','h11'),paired('cost-row-specialized-native-postloop','cost-row-specialized-postloop-copy-control'))])
 for label in ['cost-row-ring-entry-no-roundtrip-no-refill-wait','cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops','cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32','cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread','cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-lr-maps','cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps']:
  if label in runs[0]['timing']:checks[label.removeprefix('cost-row-')]=residual([g-h for g,h in zip(paired('g6','g5'),paired(label,'h5'))])
 label='cost-row-specialized-native-postloop-eligibility-no-duplicate-loads'
 if label in runs[0]['timing']:checks['direct_native_postloop_capture_without_duplicate_hand_loads']=residual([g-h+p for g,h,p in zip(paired('g12','g11'),paired('h12','h11'),paired(label,'cost-row-specialized-postloop-eligibility-copy-control'))])
 label='cost-row-specialized-native-postloop-captured-guards'
 if label in runs[0]['timing']:checks['direct_native_postloop_exact_captured_guards']=residual([g-h+p for g,h,p in zip(paired('g12','g11'),paired('h12','h11'),paired(label,'cost-row-specialized-captured-guard-copy-control'))])
 if 'cost-row-direct-generated-resource-fold-output-abi' in runs[0]['timing']:
  checks['direct_native_postloop_captured_guards_joint_placement']=residual([g-h+p for g,h,p in zip(paired('g12','g11'),paired('cost-row-direct-generated-resource-fold-output-abi','h11'),paired('cost-row-specialized-native-postloop-captured-guards','cost-row-specialized-captured-guard-copy-control'))])
 label='cost-row-unroll-native-setup-native-postloop-eligibility'
 if label in runs[0]['timing']:
  # The joint probe is measured directly; remove only its matched preservation control overhead.
  full=times(label);control=times('cost-row-unroll-native-setup-postloop-eligibility-copy-control');bare=times('cost-row-unroll-native-setup');before=times('h9');generated=paired('g10','g9')
  checks['unroll_native_setup_and_postloop_split']=residual([g-(f-c+b-h) for g,f,c,b,h in zip(generated,full,control,bare,before)])
 label='cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads'
 if label in runs[0]['timing']:
  full=times(label);control=times('cost-row-unroll-native-setup-postloop-eligibility-copy-control');bare=times('cost-row-unroll-native-setup');before=times('h9');generated=paired('g10','g9')
  checks['unroll_native_setup_postloop_without_duplicate_hand_loads']=residual([g-(f-c+b-h) for g,f,c,b,h in zip(generated,full,control,bare,before)])
 label='cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads'
 if label in runs[0]['timing']:
  full=times(label);control=times('cost-row-unroll-native-setup-postloop-eligibility-copy-control');bare=times('cost-row-unroll-native-setup');before=times('cost-row-register-no-bridge');generated=paired('g10','g9')
  checks['unroll_native_setup_postloop_matched_predecessor_bridge']=residual([g-(f-c+b-h) for g,f,c,b,h in zip(generated,full,control,bare,before)])
  if 'cost-row-register-no-bridge-generated-vgpr-context' in runs[0]['timing']:
   before=times('cost-row-register-no-bridge-generated-vgpr-context')
   checks['unroll_native_setup_postloop_matched_predecessor_vgpr_context']=residual([g-(f-c+b-h) for g,f,c,b,h in zip(generated,full,control,bare,before)])
 coefficients={
  'prologue_generated_mechanism_late_reducer_context':{'g5':1,'g4':-1,'cost-row-predecessor-map-split-index-four-peer-context-late-reducer':-1,'cost-row-predecessor-four-peer-context-late-reducer':1},
  'ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps':{'g6':1,'g5':-1,'cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps':-1,'h5':1},
  'unroll_native_setup_postloop_matched_predecessor_vgpr_context':{'g10':1,'g9':-1,'cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads':-1,'cost-row-unroll-native-setup-postloop-eligibility-copy-control':1,'cost-row-unroll-native-setup':-1,'cost-row-register-no-bridge-generated-vgpr-context':1},
  'specialized_without_bundled_second_setup':{'g11':1,'g10':-1,'h11':-1,'cost-row-unroll-native-setup':1},
  'direct_native_postloop_captured_guards_joint_placement':{'g12':1,'g11':-1,'cost-row-direct-generated-resource-fold-output-abi':-1,'h11':1,'cost-row-specialized-native-postloop-captured-guards':1,'cost-row-specialized-captured-guard-copy-control':-1},
 }
 for key,terms in coefficients.items():
  if not all('noise-copy-'+label in runs[0]['timing'] for label in terms):continue
  originals={v['label']:v for v in manifest['variants']}
  for label in terms:
   assert originals[label]['sha256']==originals['noise-copy-'+label]['sha256']
   assert originals[label]['spec'].split('=',1)[1]==originals['noise-copy-'+label]['spec'].split('=',1)[1]
  copied=[sum(sign*times('noise-copy-'+label)[i] for label,sign in terms.items()) for i in range(3)]
  actual=[sum(sign*times(label)[i] for label,sign in terms.items()) for i in range(3)]
  assert all(abs(a-b)<1e-12 for a,b in zip(actual,checks[key]['per_order_us']))
  null=[a-b for a,b in zip(actual,copied)]
  null_noise=max(abs(st.median(null)),max(null)-min(null))
  check=checks[key]
  check['identical_computation_null']=dict(coefficients=terms,copied_normalization_per_order_us=copied,null_per_order_us=null,null_paired_median_us=st.median(null),null_spread_us=max(null)-min(null),noise_us=null_noise,source_hashes_and_launch_specs_identical=True)
  check['comparison_noise_before_matched_null_us']=check['comparison_noise_us']
  check['within_measured_noise_before_matched_null']=check['within_measured_noise']
  check['comparison_noise_us']=max(check['comparison_noise_us'],null_noise)
  check['within_measured_noise']=abs(check['paired_median_us'])<=check['comparison_noise_us']
 result.append(dict(M=M,physical_gpu=G,tag=tag,rows=rows,probes=probes,normalized_steps=checks))
(W/'evidence/review1/row-attribution.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps([{**{'M':x['M']},**x['normalized_steps']} for x in result],indent=2))
