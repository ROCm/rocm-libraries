"""Freeze one complete paired set and its exact generator source identity."""
from pathlib import Path
import subprocess as sp,json,hashlib,re,statistics as st,sys
w=Path(__file__).resolve().parents[1];co=w/'checkout';tag=sys.argv[1] if len(sys.argv)>1 else 'review3develop';root='projects/hipblaslt/tensilelite/tensilelite';mp=root+'/Components/Subtile/mxopt';case='projects/hipblaslt/prototypes/mxopt/m1152-n2048-k5120';url='https://github.com/rkayaith/rocm-libraries/blob/{TAG}/'+case+'/'
git=lambda *a:sp.check_output(['git',*a],cwd=co,text=True).strip()
kernel_dir=__import__('os').environ.get('CONV_KERNELS','develop-kernels');source=git('rev-parse',__import__('os').environ.get('CONV_SOURCE_REF','HEAD'));base_tag=__import__('os').environ.get('CONV_BASE_TAG','mxopt-v13');base=git('rev-parse',base_tag);summary=json.loads((w/'evidence'/f'{tag}-summary.json').read_text());chain=json.loads((w/'specs'/f'{tag}-chain.json').read_text());runs=[json.loads((w/'evidence/remote-results'/f'{tag}-long-r{i}.json').read_text()) for i in range(1,4)]
desc={
 'tuned':'Existing MT128x96x256 parameters, four waves, PGR2, PLR0, static grid198, inline activation.',
 'preshuffle':'Read host COL16_4R16 preshuffled weights into the native LDS layout.',
 'registers':'Read preshuffled weights directly into native operand registers with typed completion waits.',
 'wide':'Pack adjacent native BF16 pairs into wider fused stores.',
 'whole_line':'Stage native BF16 output packs in whole-line LDS layout.',
 'decoupled':'Separate wave-local weight completion from cross-wave activation publication.',
 'ring_barrier':'Retire prefetched LDS operands at the publication wait; keep startup WAR and remove later redundant WAR barriers after scale preload.',
 'lookahead':'Prefetch two weight tiles into three disjoint native register banks.',
 'scale_preload':'Preload complete expanded SA/SB scale panels once.',
 'specialized':'Compute fixed contiguous tile SRDs and B geometry with guarded native setup.',
 'early_weights':'Issue the first two weight tiles before native geometry setup.',
 'ring':'Place B tiles in four 24-KiB LDS stages with fixed lane addresses.',
 'wide_copies':'Copy four token rows across each whole K tile into row-major swizzled LDS.',
 'copy_order':'Issue distant weights early and future activation copies late.',
 'compact':'Represent weight scales in 32-row groups and compact their LDS panel; activation scales stay expanded.',
 'store_hint':'Set the existing NonTemporalD=4 parameter.',
 'custom_store':'Emit guarded direct BF16 stores from the terminal native accumulators.',
 'direct_entry':'Hoist direct-store eligibility into the prefetch window.',
 'trim':'Avoid the terminal register-bank adapter on the guarded direct-store path.',
 'byte_scales':'Read each compact weight-scale byte and select its low byte directly.',
 'activation_ahead':'Prefetch activations four tiles ahead into the retired four-stage LDS slot.',
 'spread_ahead':'Spread distant weights early, next-tile LDS reads in the middle, and retired-stage activation copies late.',
 'prologue_trim':'Use guarded closed-form partition and mapping setup; defer LDS geometry and skip generic setup unused by the native loop.',
 'cross_tile':'Read next-tile SA/SB scales while current native MFMAs execute.',
 'acc_zero':'Initialize each accumulator with the first K tile MFMA using literal zero C, replacing explicit accumulator clears.'}
paired_spreads=[]
for i in range(len(chain)):
 prev=f'g{i-1}' if i else 'prod';v=[r['timing'][f'g{i}']['median_us']-r['timing'][prev]['median_us'] for r in runs];paired_spreads.append(max(v)-min(v))
noise=max(paired_spreads+[summary['rows'][-1]['hand_gap_spread_us'],summary['noise_us']]);rows=[]
for i,(r,s) in enumerate(zip(chain,summary['rows'])):
 added=next((x for x in r['mxopts'] if i==0 or x not in chain[i-1]['mxopts']),None);opt,_,variant=(added or '').partition('.')
 req=ev=None
 prerequisites={'preshuffle':('registers','Direct register delivery consumes the preshuffled weight panel.'),
  'wide':('whole_line','Whole-line output transposition consumes the native adjacent BF16 pair packs.'),
  'whole_line':('custom_store','The guarded custom store requires whole-line-output-store.n2048 and uses its LDS lane layout.'),
  'decoupled':('lookahead','Wave-local weight completion enables weight lookahead without a cross-wave rendezvous.'),
  'scale_preload':('ring_barrier','Scale panels in non-reused LDS allow the publication barrier to retire prefetched B operands before current-stage refill.'),
  'lookahead':('ring_barrier','The current B tile must be prefetched before the publication barrier can retire its LDS reads.'),
  'ring':('activation_ahead','Four disjoint LDS slots are required to refill the retired slot four activation tiles ahead.'),
  'wide_copies':('spread_ahead','Load spreading schedules the whole-row activation DMA atoms in the late refill window.'),
  'compact':('byte_scales','Direct byte-scale reads require the compact 32-row scale panel.')}
 if s['delta_prev_us'] > 0 and r['label'] in prerequisites:
  later,reason=prerequisites[r['label']];j=next(j for j,v in enumerate(chain) if v['label']==later)
  req=next((x.split('.')[0] for x in chain[j]['mxopts'] if x not in chain[j-1]['mxopts']),None)
  ev=reason+f" This row is {s['median_us']:.6f} us (paired previous {s['delta_prev_us']:+.6f} us); the required later row is {summary['rows'][j]['median_us']:.6f} us (paired previous {summary['rows'][j]['delta_prev_us']:+.6f} us, hand gap {summary['rows'][j]['paired_hand_gap_us']:+.6f} us). A cumulative improvement is not an isolated ablation of the prerequisite."
 elif s['delta_prev_us'] > 0:
  ev=f"Paired regression {s['delta_prev_us']:+.6f} us, with per-row spread {paired_spreads[i]:.6f} us; no feature-specific later prerequisite is claimed. This remains an unresolved row if larger than measurement noise."
 p=w/kernel_dir/f"{r['label']}-plsin1.s"
 rows.append(dict(opt=opt or None,variant=variant or None,params=r['params'],mxopts=r['mxopts'],description=desc[r['label']],kernel=url+'kernels/'+p.name,kernel_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),median_us=s['median_us'],delta_prev_us=s['delta_prev_us'],delta_prev_pct=s['delta_prev_pct'],delta_flydsl_us=s['delta_flydsl_us'],required_by=req,required_by_evidence=ev,hand_us=s['hand_us'],hand_median_us=s['hand_us'],paired_hand_gap_pct=st.median((v['timing'][f'g{i}']['median_us']/v['timing'][f'h{i}']['median_us']-1)*100 for v in runs),paired_prev_spread_us=paired_spreads[i],hand_index=r['hand_index'],hand_label=json.loads((w/'specs/hand-chain.json').read_text())[r['hand_index']]['label'],paired_hand_gap_us=s['paired_hand_gap_us'],paired_hand_gaps_us=s['paired_hand_gaps_us'],label=r['label'],paired_hand_step_us=(st.median(v['timing'][f'h{i}']['median_us']-v['timing'][f'h{i-1}']['median_us'] for v in runs) if i else None),paired_step_difference_us=(st.median((v['timing'][f'g{i}']['median_us']-v['timing'][f'g{i-1}']['median_us'])-(v['timing'][f'h{i}']['median_us']-v['timing'][f'h{i-1}']['median_us']) for v in runs) if i else None),both_mode_kernel_sha256={str(m):hashlib.sha256((w/kernel_dir/f"{r['label']}-plsin{m}.s").read_bytes()).hexdigest() for m in (0,1)}))
opts={r['opt'] for r in rows if r['opt']};hacks=[];commits=[]
for line in git('log','--reverse','--format=%H %s','9e4b647c6c8..HEAD').splitlines():
 sha,sub=line.split(' ',1)
 if sub.startswith('mxopt results '):continue
 name=sub.removeprefix('mxopt ').split(':',1)[0]
 if name in opts or name=='common':commits.append(dict(sha=sha,subject=sub,opt=name,kind='new' if name in ('byte-scale-reads','accumulator-zero-init') else 'fixup'))
for opt in sorted(opts):
 c=next(c for c in commits if c['opt']==opt);mod=mp+'/'+opt.lower().replace('-','_')+'.py';after=(co/mod).read_text();before=sp.run(['git','show',base+':'+mod],cwd=co,capture_output=True,text=True).stdout
 prefix='mxopt.'+Path(mod).stem+'.';hooks=[];beforehooks=[]
 for ref,target in [(source,hooks),(base,beforehooks)]:
  result=sp.run(['git','grep','-n','-F',prefix,ref,'--',root],cwd=co,capture_output=True,text=True)
  for line in result.stdout.splitlines():
   parts=line.split(':',3)
   if len(parts)==4 and parts[1]!=mod:target.append(dict(file=parts[1],line=int(parts[2]),text=parts[3]))
 num=git('diff','--numstat',base,'--',mod).split();add,remove=(int(num[0]),int(num[1])) if num else (0,0)
 hacks.append(dict(opt=opt,variant=next(r['variant'] for r in rows if r['opt']==opt),module=mod,squashed_sha=c['sha'],lines_added=add,lines_removed=remove,hook_sites=[f"{x['file']}:{x['line']}" for x in hooks],gate='gfx950 MXFP8 TN descriptor1152x2048x5120, MIWaveTile[2,6], MIWaveGroup[4,1], DU256, PGR2/PLR0, GSU0 StaticGrid; exact variant and prerequisites.',used_by=['m1152-n2048-k5120'],module_loc_before=len(before.splitlines()),module_loc_after=len(after.splitlines()),hook_count_before=len(beforehooks),hook_count_after=len(hooks),longest_hook_line_before=max([len(x['text']) for x in beforehooks] or [0]),longest_hook_line_after=max([len(x['text']) for x in hooks] or [0])))
checks={}
for mode in ['full','head','tail','negative']:
 p=w/'evidence/remote-results/validation'/f'{tag}-{mode}.json';d=json.loads(p.read_text());checks[mode]=dict(pass_=d['validation_pass'],slots=d['slots'],kernels=len(d['check']))
hazards={p.stem:json.loads(p.read_text()) for p in (w/'evidence'/('hazards-combined242' if (w/'evidence'/'hazards-combined242').exists() else 'hazards-review3-develop')).glob('*.json') if p.stem.rsplit('-plsin',1)[0] in {r['label'] for r in chain}}
proposal=[dict(name='accumulator-zero-init',problem='The previous epilogue-trim row combined terminal register-bank trimming and first-MFMA accumulator initialization.',solution='Split the zero-C first MFMA and removal of explicit accumulator clears into their own guarded N2048 hack and row.',closest_existing=['epilogue-trim'],closest_existing_shortnames=['epilogue-trim'],why_not_existing='OPT-AUDIT.md explicitly separates accumulator initialization from epilogue setup/wait trimming; the report shortname is pending that split.',evidence='REVIEW3-RESPONSE.md',row_delta_us=next(r['delta_prev_us'] for r in rows if r['label']=='acc_zero'))]
out=dict(agent='conv2048',mxopt_base_tag=base_tag,mxopt_base_sha=base,squashed_candidate='mxopt-conv2048-squashed '+source,candidate_identity_note='Source-only candidate; a results-only delivery commit follows. Develop generator and complete develop runtime; frozen branch-built hand references measured in the same run.',status=__import__('os').environ.get('CONV_VERDICT','REVIEW3_OPEN'),commits=commits,shapes=[dict(M=1152,N=2048,K=5120,flydsl_us=summary['flydsl_us'],default_us=summary['default_us'],default_kernel=url+'kernels/default/2048_5120_1152.disasm',noise_us=noise,identical_copy_gap_us=summary['noise_us'],window_method='Three processes with rotated orders, each with forward/reverse 3-second sustained windows; last2s median per window, then median over two passes.',rows=rows,final_paired_hand_gap_us=summary['rows'][-1]['paired_hand_gap_us'])],hacks=hacks,proposals=proposal,affected_chains=[],validation=dict(batch=checks,timing_orders=3,rotated_slots=26,fp32_tolerance='Every element: abs(error) <= abs(ref)*2**-7 + RMS(ref)*2**-10; finite output, correct shape and relL2 < 5e-3.',determinism=20,stress=300,hazard_counts={k:dict(sites=v['sites'],counts=v['counts'],warnings=v['warnings']) for k,v in hazards.items()},accepted_kernel_count=len(json.loads((w/'evidence/sourcev13accum-accepted-identity.json').read_text())),accepted_evidence='drivers/evidence/remote-results/acceptedv13accum.log',prefix_evidence='drivers/evidence/sourcev13accum-prefix-checks.json',host='smci355-ccs-aus-n11-09.cs-aus.dcgpu',physical_gpu=4,logical_gpu=0,bdf='0000:85:00.0',max_power_w=summary['max_power_w'],grant_end='2026-12-15T07:10:00Z',input_rotation=runs[0].get('slot_check'),software_identity='drivers/evidence/develop-results/container-develop-gpu4.json, develop-full-ci-install-audit.json, torch-smoke.json, aiter-smoke.json and retained capture/source manifests',kernels_per_call=json.loads((w/f'evidence/remote-results/graph-counts-{tag}.json').read_text())['graph_counts'],graph_count_evidence='drivers/evidence/remote-results/graph-counts-{tag}.json'.format(tag=tag),gpu_timing_excludes='Python dispatch and per-invocation heuristic selection',per_call_preparation='Inputs quantized and layouts prepared outside all timed callables; no per-call state reset moved outside capture.'),all_off_identical=True,accepted_outputs_identical=True)
out['diagnostics'] = json.loads((w/'evidence/diagnostics-summary.json').read_text())
out['validation']['accepted_identity'] = 'drivers/evidence/sourcev13accum-accepted-identity.json'
out['validation']['standalone_reproduction'] = 'drivers/evidence/standalone50-identity.json'
out['validation']['source_sha'] = source
out['validation']['per_kernel_inter_run_variation'] = json.loads((w/'evidence'/f'{tag}-batch-audit.json').read_text())['per_kernel_variation']

out['measured_final_attribution'] = json.loads((w/'evidence'/f'{tag}-cost-attribution.json').read_text()) if (w/'evidence'/f'{tag}-cost-attribution.json').exists() else {}

out['measured_intermediate_attribution'] = json.loads((w/'evidence/review3-calibrated-regions.json').read_text())

if (w/'evidence/review3-native-registers-summary.json').exists():out['supplementary_actual_register_probes'] = json.loads((w/'evidence/review3-native-registers-summary.json').read_text())

out['validation']['source_worktree_diff'] = git('diff','--stat')
out['validation']['hazard_scan_limitations'] = 'The two unchanged tuned kernels retain190 stock-pattern sites (PLSIN0:86, PLSIN1:104); the48 optimized kernels report0sites. Stock count/category identity is retained in hazards-combined242-comparison.json. Computed s_setpc targets are not followed; warnings delimit coverage.'
out['validation']['synchronization_fix'] = 'Startup WAR retained; later publication wait retires prefetched B LDS operands, and barrier-removal requires scale-preload. Earlier correctness failures remain in diagnostics.'
out['validation']['rotated_att_evidence'] = 'drivers/evidence/att-rot84-summary.json'
(w/'results.json').write_text(json.dumps(out,indent=2)+'\n')
text=[f'# M=1152 N=2048 K=5120 generator conversion',f'The fully validated {len(rows)}-row generated chain ends at {rows[-1]["median_us"]:.6f} us versus paired hand {rows[-1]["hand_median_us"]:.6f} us, a {rows[-1]["paired_hand_gap_us"]:+.6f} us gap. The final cost attribution and intermediate-row findings are recorded in REVIEW3-RESPONSE.md. Default hipBLASLt is {summary["default_us"]:.6f} us and FlyDSL is {summary["flydsl_us"]:.6f} us.', 'These are hipBLASLt descriptor dimensions: PyTorch X=[2048,5120], W=[1152,5120], Y=[2048,1152]. The complete chain is measured on physical GPU 4; independent diagnostic probes also use authorized physical GPU 3. All 26 rotated input slots exceed 400 MiB. Every row in both PostLoopStoreInNll modes passed elementwise FP32 checks, 20 determinism repeats, 300 stress launches, wrong-scale negative and head/tail guards.', 'The sustained timer uses two alternating 3-second windows per kernel, reports the last 2 seconds of each, and takes the median across three rotated process orders. See results.json for the exact tolerance, paired deltas, noise, hashes, source identity and validation evidence.', '| Row | Added mechanism | Generated us | Paired previous us | Hand row | Hand us | Paired hand gap us |', '| --- | --- | ---: | ---: | --- | ---: | ---: |']
for i,r in enumerate(rows):text.append(f"| {i} [{r['label']}]({r['kernel']}) | {r['opt'] or 'existing parameter'} | {r['median_us']:.6f} | {r['delta_prev_us']:+.6f} | {r['hand_label']} | {r['hand_median_us']:.6f} | {r['paired_hand_gap_us']:+.6f} |")
text+=['', 'The safety chain orders lookahead, scale-preload, and ring-barrier-removal separately. Barrier removal retains startup WAR and uses later publication waits/barriers to retire prefetched current B operands; full scale panels remain in non-reused LDS. The earlier full31 source failed rare correctness checks and is retained only as diagnostic evidence.', '', 'The compact row selects the MXBlockFreeA=32 input contract as part of the compact-scale optimization; the generation driver derives that representation from the MxOpts entry. All other input scale contracts remain as recorded in drivers/specs/config.json.', '', '| Hack | Module LOC before/after | Hooks before/after | Longest hook line before/after | Added/removed LOC |', '| --- | ---: | ---: | ---: | ---: |']
for h in hacks:text.append(f"| {h['opt']}.{h['variant']} | {h['module_loc_before']}/{h['module_loc_after']} | {h['hook_count_before']}/{h['hook_count_after']} | {h['longest_hook_line_before']}/{h['longest_hook_line_after']} | +{h['lines_added']}/-{h['lines_removed']} |")
text+=['', 'The N2048 extensions retain native tensor/register maps and instruction emitters. The decoupled owner needs a separate exact-shape schedule; wide-row copies need a different swizzled LDS mapping; custom stores pack the native accumulator map with guarded eligibility. Those mechanisms explain the module growth. Each row adds one mechanism. Accumulator initialization is split from terminal trimming; repeated hand comparisons reflect documented splits in the frozen hand chain.', '',f'Source candidate {source}; base {base_tag} {base}. All 416 accepted kernels reproduce byte for byte. Supported tuned/NTD-only all-off configurations reproduce the develop base. Prefix and mechanical review results are retained verbatim in drivers/evidence; any outstanding findings are listed in the final review notes.', '', 'Assembly comes directly from native generator objects; no finished assembly is patched. No pushes were made. The hand reference is cf889a9b. Experimental sets and failed generation/validation records are preserved separately from the final chain.']
text += ['', 'DIAGNOSTICS.md records adopted changes, rejected experiments, validation failures and attribution limits. The previously delivered +2.497105 us gap is reduced by '+f'{2.497105-summary["rows"][-1]["paired_hand_gap_us"]:.6f}us'+', with final and intermediate-row actual instruction replacement evidence reported in REVIEW3-RESPONSE.md. Independent probe medians are never added.', '', 'The original coordinator gencheck report is drivers/evidence/gencheck-final.log. All 24 source prefixes pass, supported all-off configurations match, and all 416 latest accepted kernels are unchanged; no accepted chain requires re-timing. The two unchanged tuned kernels retain the identical shipped hazard pattern (86/104 sites); the48 optimized kernels report no sites. Computed-branch warnings delimit scanner coverage.']
(w/'RESULTS.md').write_text('\n\n'.join(text[:4])+'\n\n'+'\n'.join(text[4:])+'\n');print('WROTE',len(rows),'rows')
