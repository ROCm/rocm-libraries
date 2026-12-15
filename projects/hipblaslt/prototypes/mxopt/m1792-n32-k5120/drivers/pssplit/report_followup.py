# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Publish full tables and same-GPU controls for the XCC row consolidation."""
from pathlib import Path
import gzip,json,statistics as st,sys
W=Path(__file__).resolve().parents[1];P=W/'checkout/projects/hipblaslt/prototypes/mxopt';proof=json.loads((W/'followup1/previous-noise-proof.json').read_text());texts=[];shapes=[]
for case in (sys.argv[1:] or ['m1152-n32-k5120','m1792-n32-k5120']):
 C=P/case;E=C/'drivers/pssplit';p=C/'results.json';d=json.loads(p.read_text());s=d['shapes'][0];runs=[json.loads((W/'remote-results'/f'{case}-std-r{i}.json').read_text()) for i in [1,2,3]];previous=next(q for q in proof if q['case']==case)
 duplicate=[abs(q['timing']['sacL']['median_us']-q['timing']['sacR']['median_us']) for q in runs];drivers=[dict(kind='duplicate-gap',label='sacL/sacR',value_us=max(duplicate),per_order_us=duplicate)]
 for mode,rows in s['rows_by_plsin'].items():
  for row in rows[1:]:
   ds=[q['timing'][row['timing_label']]['median_us']-q['timing'][row['paired_previous_label']]['median_us'] for q in runs];drivers.append(dict(kind='adjacent-pair-spread',label=row['timing_label']+' minus '+row['paired_previous_label'],value_us=max(ds)-min(ds),per_order_us=ds))
 for label in runs[0]['timing']:
  if label in ['sacL','sacR']:continue
  ds=[q['timing'][label]['median_us']-q['timing']['base_p1']['median_us'] for q in runs];drivers.append(dict(kind='variant-versus-base-spread',label=label+' minus base_p1',value_us=max(ds)-min(ds),per_order_us=ds))
 drivers.sort(key=lambda q:-q['value_us']);assert abs(drivers[0]['value_us']-s['noise_us'])<1e-10;s['noise_drivers']=drivers[:5]
 d['previous_gpu3_noise']=previous;comparison=[];labels=['prologue-trim','lds-ring','splitk-reducer-store','AIHPBLAS-5998-preshuffle','preshuffle-to-registers','k-loop-unroll','specialized-prologue','direct-epilogue-entry','kernarg-preload-loads']
 for mode in ['1','0']:
  for i,label in enumerate(labels):
   row=next(q for q in s['rows_by_plsin'][mode] if q['label']==label);new=row['timing_label'];prev=row['paired_previous_label'];old='old_xcc8_'+label+'_p'+mode;op='old_xcc8_'+(labels[i-1] if i else 'splitk-xcd-colocation')+'_p'+mode
   nd=[q['timing'][new]['median_us']-q['timing'][prev]['median_us'] for q in runs];od=[q['timing'][old]['median_us']-q['timing'][op]['median_us'] for q in runs];changes=[a-b for a,b in zip(nd,od)];effect=[q['timing'][new]['median_us']-q['timing'][old]['median_us'] for q in runs]
   comparison.append(dict(row=label,mode=int(mode),new_step_us=st.median(nd),old_xcc8_step_us=st.median(od),step_change_us=st.median(changes),step_change_by_order_us=changes,step_change_spread_us=max(changes)-min(changes),kernel_effect_us=st.median(effect),beyond_chain_noise=abs(st.median(changes))>s['noise_us'],new_label=new,old_label=old))
 s['xcc_removal_comparison']=comparison
 rejected=[]
 for order in [1,2,3]:
  files=sorted((W/'remote-results').glob(f'{case}-std-r{order}-discard*.json'))
  for f in files:
   n=f.stem.rsplit('discard',1)[1];g=W/'remote-results'/f'{case}-std-r{order}-attempt{n}.gate.json';gate=json.loads(g.read_text());dr=json.loads(f.read_text());drift={label:abs(v['median_us']/st.median(q['timing'][label]['median_us'] for q in runs[:order-1])-1) if order>1 else 0 for label,v in dr['timing'].items()};rejected.append(dict(order=order,attempt=int(n),reason='Existing all-kernel 2% drift gate; excluded from every published median/delta',max_drift_pct=100*max(drift.values()),foreign_vram_max=gate['foreign_vram_max'],foreign_gfx_growth=gate['foreign_gfx_growth']))
 s['rejected_timing_attempts']=rejected;s['kernels_per_call']={'default':1,'flydsl':1,'generated':1,'explicit_memsets':0,'evidence':'drivers/pssplit/calls.json'}
 for mode,rows in s['rows_by_plsin'].items():
  for row in rows[1:]:
   row['pair_noise_us']=row['delta_prev_spread_us']
   if row['label']=='splitk-xcd-colocation':row['native_parameter_effects']={'WorkGroupMappingXCC':[1,8]}
 s['rows']=s['rows_by_plsin']['1']
 manifest=json.loads((W/'remote-specs'/('run-'+case+'.json')).read_text())[0]
 controls=[dict(case=case,label=v['label'],mode=v['mode'],kind='accepted',config=v['config'],sha256=v['sha256'],kernel='https://github.com/rkayaith/rocm-libraries/blob/mxopt-v18/projects/hipblaslt/prototypes/mxopt/'+case+'/kernels/generated/'+v['row_label']+'-plsin'+str(v['mode'])+'.s') for v in manifest['variants'] if v['label'].startswith('old_xcc8')]
 (E/'specs/old-xcc8-controls.json').write_text(json.dumps(controls,indent=2)+'\n')
 (E/'previous-noise-proof.json').write_text(json.dumps(previous,indent=2)+'\n');(E/'xcc-removal-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
 for i in [1,2,3]:
  src=W/'followup1/gpu3-remote-results'/f'{case}-std-r{i}.json';dst=E/'previous-gpu3'/ (src.name+'.gz');dst.parent.mkdir(exist_ok=True);dst.write_bytes(gzip.compress(src.read_bytes(),mtime=0))
 lines=[f'hipBLASLt descriptor M={s["M"]}, N=32, K=5120; PyTorch X=[32,5120], W=[{s["M"]},5120], Y=[32,{s["M"]}]. One `splitk-xcd-colocation` row combines native XCC8 with the explicit tile-owner map immediately before `partial-store-scope` (required by partial-store-scope). The previous early parameter-only XCC8 row is removed. Prologue-trim through kernarg-preload-loads use XCC1. Other optimizations keep their order.',
 f'All chain rows, both PLSIN modes, FlyDSL, exact tuned controls and the previous XCC8 intermediate kernels were timed in the same three rotated process orders on smci355-ccs-aus-m13-29 physical GPU5. {s["slots"]} slots rotate {s["rotation_mib"]:.2f} MiB. Maximum power {s["power_w_max"]:.1f} W. Default/tuned values remain exactly mxopt-v18. Each callable launches one GPU kernel and no explicit memset.',
 f'Chain noise is {s["noise_us"]:.6f} us: the maximum of the duplicate-kernel gap, adjacent-row paired-delta spreads, and all variant-versus-base paired-delta spreads. The table noise is the adjacent pair spread (max minus min across the three orders). Every base-and-later row passed full strict FP32 every slot, 20-repeat determinism, 300 stress, wrong-scale negative and head/tail guards in both modes. Static hazard scans cover all row kernels; the colocation and scope kernels have zero sites.']
 if rejected:lines.append('Rejected paired attempts are excluded from every table and noise calculation: '+ '; '.join(f'order {q["order"]} attempt {q["attempt"]}, maximum drift {q["max_drift_pct"]:.4f}%, foreign VRAM {q["foreign_vram_max"]} B / activity growth {q["foreign_gfx_growth"]}' for q in rejected)+'. The accepted set still contains three complete rotated orders.')
 lines.append(('For M=1152, 36 output tiles are padded to 40 whole-tile owners / 160 workgroups; 16 idle workgroups exit before weight reads. For raw workgroup r, the map computes tile=8*(r>>5)+(r&7) and split=(r>>3)&3, so all four peers of a tile have the same XCD owner tile&7.' if s['M']==1152 else 'For M=1792, 56 output tiles already divide across eight XCDs: the grid remains 224 workgroups, with no physical padding. The explicit map interleaves whole-tile owners and keeps the four peers of each tile together; the scope hook requires this explicit proof for both shapes.'))
 lines.append('The partial-store-scope row changes exactly six instruction modifiers: four partial stores lose sc0/sc1, the arrival atomic keeps device scope sc0, and the flag reset becomes temporal. It changes no arithmetic, waits, instruction order or launch geometry. The map-only and scope kernels differ only in these six modifiers in both modes; see the scope-only diffs in drivers/pssplit/. Existing specialized-prologue and kernarg-preload-loads maps now respect the row-configured XCC1 before colocation; their accepted XCC8 behavior and every other case kernel remain byte-identical. All 480 generated row/mode records assembled, 76 distinct all-off configs match mxopt-v18, and four modified hack prefixes reproduce 1010 selected records exactly. Source revisions, the clean source diff and hashes are recorded in drivers/pssplit/source-identity.json.gz.')
 leader=drivers[0];lines.append(f'Fresh GPU5 noise is driven by {leader["kind"]} for {leader["label"]}, {leader["value_us"]:.6f} us; the three values are '+', '.join(f'{v:+.6f}' for v in leader['per_order_us'])+' us. The duplicate gaps are '+', '.join(f'{v:.6f}' for v in duplicate)+' us.')
 for mode in ['1','0']:
  lines+=[f'PLSIN {mode}', '| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |','| --- | ---: | ---: | ---: | --- | --- |']
  lines.append(f'| default (historical) | {s["default_us"]:.6f} | — | historical | — | [assembly]({s["default_kernel"]}) |')
  for i,row in enumerate(s['rows_by_plsin'][mode]):
   number=lambda x:'not timed historically' if x is None else f'{x:.6f}'
   lines.append(f'| {row["label"]}'+(' (historical)' if i==0 else '')+f' | {number(row["median_us"])} | {number(row["delta_prev_us"]) if i else "historical"} | {number(row.get("pair_noise_us")) if i else "historical"} | {row.get("required_by") or "—"} | [assembly]({row["kernel"]}) |')
 lines+=['The XCC1 versus XCC8 step comparisons below use old XCC8 control kernels measured on GPU5 inside these same paired orders. Each step change is the median of (new-row minus its new predecessor) minus (old-row minus its old predecessor) within each order; this includes removing the preceding native-XCC8 row for prologue-trim. Differences above chain noise are marked; their mechanism order is retained.', '| Row | PLSIN | XCC1 step us | XCC8 step us | Step change us | Above chain noise |','| --- | ---: | ---: | ---: | ---: | --- |']
 for q in comparison:lines.append(f'| {q["row"]} | {q["mode"]} | {q["new_step_us"]:+.6f} | {q["old_xcc8_step_us"]:+.6f} | {q["step_change_us"]:+.6f} | {"yes" if q["beyond_chain_noise"] else "no"} |')
 if s['M']==1152:
  lines+=['Previous GPU3 chain noise 0.311782 us was driven by the identical base-kernel copies in order 1: sacL=10.392639 us, sacR=10.704421 us, gap 0.311782 us. Orders 2/3 had gaps 0.115729/0.147567 us. The next largest adjacent spread was PLSIN0 base versus tuned, 0.228889 us; its three deltas were 2.561842, 2.507876 and 2.736765 us. The previous map-only step spread was at most 0.046339 us. The reported 0.31 us therefore came from the duplicate/base controls, not the colocation step. The retained telemetry does not isolate a physical cause for that within-process difference.']
 else:
  lines+=['Previous GPU3 chain noise 0.135022 us was driven by PLSIN0 base versus tuned: order-1/2/3 deltas 2.850831, 2.715809 and 2.747697 us. Duplicate base-kernel gaps were 0.081731, 0.091293 and 0.091432 us, below that spread. This contrasts with M1152, whose larger 0.311782 us came from the duplicate gap in order 1. The retained telemetry does not isolate a physical cause for the control variability.']
 lines+=[f'Final PLSIN1 {s["rows"][-1]["median_us"]:.6f} us; FlyDSL {s["flydsl_us"]:.6f} us; paired final-minus-FlyDSL {s["final_paired_gap_us"]:+.6f} us. Source and launch configs, raw paired orders, guards, hazard scans, exact CPU identity checks, XCC8 controls and previous noise records are in `drivers/pssplit/`. To regenerate the controls with the same source hooks, use `specs/old-xcc8-controls.json` as `DEVPORT_SPEC_FILE`; their XCC8 paths are byte-identical to mxopt-v18 and their SHA256s are pinned.']
 p.write_text(json.dumps(d,indent=2)+'\n');text='\n\n'.join(x if not x.startswith('|') else x for x in lines)
 # Keep table rows contiguous while leaving each prose paragraph on one line.
 text=text.replace('|\n\n|','|\n|');(C/'RESULTS.md').write_text(text+'\n');texts.append(text);shapes.append(s)
root=json.loads((W/'results.json').read_text());root['shapes']=shapes;root['previous_gpu3_noise']=proof;(W/'results.json').write_text(json.dumps(root,indent=2)+'\n');(W/'RESULTS.md').write_text('\n\n'.join(texts)+'\n')
print('FOLLOWUP_REPORTS_DONE')
