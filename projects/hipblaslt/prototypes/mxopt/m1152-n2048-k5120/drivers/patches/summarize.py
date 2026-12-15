"""Reviewable medians and paired deltas from accepted full-CI replay records only."""
from pathlib import Path
import json,statistics as st,re,sys,fnmatch
W=Path(__file__).resolve().parents[1];R=W/'results'
def read(p):return json.loads(p.read_text())
RUN_CACHE={}
def runs(row):
 tag=row.get('id',row['shape']);out=[]
 if tag in RUN_CACHE:return RUN_CACHE[tag]
 for phase in ['long','std']:
  out=[]
  for i in range(1,7):
   p=R/f'{tag}-{phase}-r{i}.json';g=R/f'{tag}-{phase}-r{i}-gate.json'
   if p.exists() and g.exists() and read(g).get('pass_'):out.append(read(p))
  if len(out)>=3:RUN_CACHE[tag]=out;return out
 raise ValueError('fewer than three accepted paired orders: '+tag)
def median(ds,name):return st.median(d['timing'][name]['median_us'] for d in ds)
def paired(ds,a,b):return st.median(d['timing'][a]['median_us']-d['timing'][b]['median_us'] for d in ds)
def spread(ds,a,b):
 x=[d['timing'][a]['median_us']-d['timing'][b]['median_us'] for d in ds];return max(x)-min(x)
def measured(row):
 ds=runs(row);names=list(ds[0]['timing']);vmap={v['label']:v for v in row['variants']};vmap['flydsl']={'kind':'AITER shipped config'}
 return dict(shape=row['shape'],M=row['M'],N=row['N'],K=row['K'],runs=len(ds),window_method=ds[0].get('window_method','standard'),slots=ds[0]['slots'],variants={name:dict(median_us=median(ds,name),paired_delta_vs_default_us=paired(ds,name,'prod'),paired_delta_vs_flydsl_us=paired(ds,name,'flydsl'),kind=vmap.get(name,{}).get('kind','sacrificial copy'),sha256=vmap.get(name,{}).get('sha256'),source=vmap.get(name,{}).get('spec'),validation=[d['check'].get(name) for d in ds],rotation=[d['slot_check'].get(name) for d in ds]) for name in names},copy_spread_us=max(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']) for d in ds),not_remeasured=[v for v in row['variants'] if v.get('not_remeasured')])
status=read(W/'specs/status-manifest.json');summary=[measured(r) for r in status];
assert len(summary)==48 and sum('ours' in r['variants'] for r in summary)==10 and sum('tuned' in r['variants'] for r in summary)==13
for r in summary:
 r['default_us']=r['variants']['prod']['median_us'];r['flydsl_vllm_config_us']=r['variants']['flydsl']['median_us'];r['case_study_final_us']=r['variants'].get('ours',{}).get('median_us');r['generated_parameter_alternative_us']=r['variants'].get('tuned',{}).get('median_us')
(W/'status-table.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Full CI ROCm case-study remeasurement','', 'All matrix dimensions below are hipBLASLt descriptor dimensions, M=output features, N=tokens and K=input features. STEP 0 uses the complete CI run 46930039836 installation with the same-date TheRock torch wheel; exact revisions, wheel URLs and hashes are recorded in [ENVIRONMENT.md](ENVIRONMENT.md).','', 'Every accepted run rotates at least 400 MiB of input and weight storage per variant, with distinct activations, activation scales, weights and weight scales per slot. Every reported kernel passes the strict FP32 check on every slot, 20 bitwise repeats, 300 stress launches, wrong-scale negative control and head/tail guard tests. Hand patches are hazard-scanned with all rules. All variants use paired runs on the same buffers, three variant orders, and sacrificial kernel copies around the default. Capped shapes use 3 s sustained replay and the final 2 s; noisy copy comparisons receive six orders. FlyDSL is the plain AITER call with the shipped vLLM config table.','', '## 48-shape status table','', '| M | N | K | hipbmm default µs | FlyDSL (vLLM config) µs | Generated parameter alternative µs | Case-study final µs | Final − FlyDSL µs |','|---:|---:|---:|---:|---:|---:|---:|---:|']
fmt=lambda x:f'{x:.3f}'
for r in summary:
 v=r['variants'];get=lambda n:fmt(v[n]['median_us']) if n in v else '—';delta=fmt(v['ours']['paired_delta_vs_flydsl_us']) if 'ours' in v else '—';lines.append(f"| {r['M']} | {r['N']} | {r['K']} | {get('prod')} | {get('flydsl')} | {get('tuned')} | {get('ours')} | {delta} |")
if '--status-only' in sys.argv:
 (W/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('STATUS_SUMMARIZED',len(summary));raise SystemExit(0)
# TASK A must have finished before this section is published.
chains=read(W/'specs/chain-manifest.json');tables=read(W/'specs/report-table-map.json');inventory=read(W/'specs/report-inventory.json');allres=[]
byshape={r['shape']:r for r in chains}
chain_quote_pairs=read(W/'specs/quote-chain-pairs.json');associations=read(W/'specs/quote-associations.json');aliases=read(W/'specs/experiment-aliases.json');amap={a['candidate']:a for a in aliases};candidates=read(W/'specs/experiment-candidates.json')
def quote_experiments(ci,qi):
 out=[]
 for n,b in chain_quote_pairs.get(f'{ci}:{qi+1}',[]):
  row=next(r for r in chains if r['case']==ci and any(v['label']==n for v in r['variants']));dd=runs(row);names=set(dd[0]['timing'])
  if n in names and b in names:out.append(dict(label=n,shape=row['shape'],median_us=median(dd,n),comparator=b,paired_delta_vs_previous_us=paired(dd,n,b),paired_range_us=spread(dd,n,b)))
  else:out.append(dict(label=n,shape=row['shape'],not_remeasured='Exact endpoint or baseline source unavailable in the chain ledger'))
 for sel in associations.get(f'{ci}:{qi+1}',[]):
  for cand in candidates:
   if cand['case']!=sel['source_case']:continue
   hs=[h for h in cand['historical_records'] if fnmatch.fnmatchcase(h['file'],sel['file']) and (sel['labels'] is None or h['label'] in sel['labels'])]
   if not hs:continue
   a=amap.get(cand['label'],{});n=a.get('measured_label');row=byshape[cand['shape']];dd=runs(row);names=set(dd[0]['timing']);base=sel['base'];bs=[]
   if base in ['prod','flydsl']:bs=[base]
   elif (ci,base) in {(2,'c11'),(2,'c07')}:
    bn={ 'c11':'b512_c11', 'c07':'b512_c07'}[base]
    if bn in names:bs=[bn]
   elif base:
    for b in candidates:
     if b['shape']==cand['shape'] and any(h['label']==base and h['file'] in {h_['file'] for h_ in hs} for h in b['historical_records']):
      bn=amap.get(b['label'],{}).get('measured_label')
      if bn in names:bs.append(bn)
   if n in names:
    rec=dict(label=n,shape=row['shape'],median_us=median(dd,n),historical_records=hs)
    if bs:rec.update(comparator=bs[0],paired_delta_vs_previous_us=paired(dd,n,bs[0]),paired_range_us=spread(dd,n,bs[0]))
    else:rec.update(comparator='flydsl',paired_delta_vs_previous_us=paired(dd,n,'flydsl'),paired_range_us=spread(dd,n,'flydsl'),historical_baseline_not_remeasured='Exact historical baseline unavailable; displayed delta is against shipped FlyDSL only')
   else:rec=dict(label=cand['label'],shape=row['shape'],historical_records=hs,not_remeasured=a.get('not_remeasured','Exact source association did not yield a validated replay'))
   if not any(r['label']==rec['label'] and r.get('comparator')==rec.get('comparator') for r in out):out.append(rec)
 return out
for ci,case in enumerate(inventory):
 lines+=['','## '+case['title'],''];caseout=dict(title=case['title'],tables=[],quoted_claims=[],leave_one_out=[]);noise=0
 for tab in [t for t in tables if t['case']==ci]:
  row=next(r for r in chains if r['case']==ci and (not tab['shape'] or r['shape']==tab['shape']));ds=runs(row);vv={v['label']:v for v in row['variants']};names=set(ds[0]['timing']);prev=None;records=[]
  lines+=['### Chain '+str(tab['table']+1)+(' — M='+str(row['M'])+' N='+str(row['N'])+' K='+str(row['K']) if tab['shape'] else ''),'','| Kernel | Produced by | µs | Δ vs previous row µs |','|---|---|---:|---:|']
  ordered_rows=[q for q in tab['rows'] if q['label']=='prod'][:1]+[q for q in tab['rows'] if q['label']!='prod']
  if not ordered_rows or ordered_rows[0]['label']!='prod':ordered_rows.insert(0,dict(label='prod',original_description='hipbmm default',original_produced_by='shipped library',original_row=None))
  for q in ordered_rows:
   name=q['label'];desc=q['original_description'];
   if name=='b512_c13':
    lines+=[f'| FlyDSL (vLLM config) | AITER shipped config | {fmt(median(ds,"flydsl"))} | — |','',f'Generated-loop branch final vs FlyDSL (vLLM config): {fmt(paired(ds,"b512_c12","flydsl"))} µs.','','Resume the re-emitted-loop branch from scale preload:','','| Kernel | Produced by | µs | Δ vs previous row µs |','|---|---|---:|---:|',f'| hipbmm default | shipped library | {fmt(median(ds,"prod"))} | — |',f'| Scale-preload branch base | hand-patched assembly | {fmt(median(ds,"b512_c11"))} | {fmt(paired(ds,"b512_c11","prod"))} |'];prev='b512_c11'
   if desc.startswith('Same kernel') and records:
    lines+=[f'| FlyDSL (vLLM config) | AITER shipped config | {fmt(median(ds,"flydsl"))} | — |','','Continuation of this chain:','','| Kernel | Produced by | µs | Δ vs previous row µs |','|---|---|---:|---:|',f'| hipbmm default | shipped library | {fmt(median(ds,"prod"))} | — |'];prev='prod'
   desc=re.sub(r'\[`([^`]+)`\]\(#[^)]+\)',r'`\1`',desc)
   if name=='m128b_la':
    desc='+ `entry-fill`: the whole 3-stage ring issued at entry, activations ahead of the third weight tile; then 4 stages, 3 K tiles ahead, all 4 filled at entry'
   desc=re.sub(r'\([^)]*(?:[0-9][^)]*µs|[0-9]+ cycles|[−+~-][0-9]+\.[0-9]+|[0-9]+\.[0-9]+\s*→)[^)]*\)', '',desc)
   desc=desc.replace('tuned-kernels','generated-parameter-search').replace('FlyDSL\'s best MI350X config','the five-way split-K decomposition').replace('FlyDSL tuned','FlyDSL (vLLM config)')
   if name not in names:
    reason=vv.get(name,{}).get('not_remeasured','no exact source-to-row association verified');lines.append(f'| {desc} | {q["original_produced_by"]} | not re-measured: {reason} | — |');records.append(dict(**q,not_remeasured=reason));prev=None;continue
   val=median(ds,name);delta=paired(ds,name,prev) if prev and name!='flydsl' else None;noise=max(noise,spread(ds,name,prev or 'flydsl'));kind=q['original_produced_by'] or vv.get(name,{}).get('kind','AITER shipped config');lines.append(f'| {desc} | {kind} | {fmt(val)} | {fmt(delta) if delta is not None else "—"} |');records.append(dict(**q,median_us=val,paired_delta_vs_previous_us=delta));prev=name
  final=next((q['label'] for q in reversed(tab['rows']) if q['label'] not in ['flydsl','prod']),None)
  if final in names:lines+=['',f'Final vs FlyDSL (vLLM config): {fmt(paired(ds,final,"flydsl"))} µs.']
  else:lines+=['','Final vs FlyDSL (vLLM config): not re-measured; the exact final source is unavailable.']
  caseout['tables'].append(dict(shape=row['shape'],rows=records,final=final,final_vs_flydsl_us=paired(ds,final,'flydsl') if final in names else None))
  # Existing isolated ablations, distinct from cumulative chain predecessors.
  family=final.rsplit('_',1)[0] if final else ''
  abls=[v for v in row['variants'] if v['label'].startswith(family+'_') and re.search(r'_(a_|loo|lo[12]|vp2.*n[lx])',v['label'])]
  if True:
   lines+=['','Leave-one-out at the final:','']
   prior=next((q['label'] for q in reversed(tab['rows'][:next(i for i,q in enumerate(tab['rows']) if q['label']==final)]) if q['label'] not in ['flydsl','prod'] ),None) if final else None
   if prior in names and final in names:
    dlt=paired(ds,prior,final);lines.append(f'- Remove the final retained optimization (`{prior}`): {fmt(median(ds,prior))} µs, Δ vs final {fmt(dlt)} µs. This is the final row’s direct predecessor, retaining all earlier optimizations.');caseout['leave_one_out'].append(dict(label=prior,median_us=median(ds,prior),paired_delta_vs_final_us=dlt,shape=row['shape'],role='remove final optimization'));noise=max(noise,spread(ds,prior,final))
   if not abls:lines.append('Other isolated leave-one-out variants: not re-measured; no exact assembly at this final is identified in the historical records.')
   for v in abls:
    n=v['label']
    if n in names and final in names:
     delta=paired(ds,n,final);lines.append(f'- `{n}`: {fmt(median(ds,n))} µs, Δ vs final {fmt(delta)} µs.');caseout['leave_one_out'].append(dict(label=n,median_us=median(ds,n),paired_delta_vs_final_us=delta,shape=row['shape']));noise=max(noise,spread(ds,n,final))
    else:lines.append(f'- `{n}`: not re-measured: {v.get("not_remeasured","final exact source unavailable")}.')
 # Timestamp and deliberately incomplete diagnostic tables are accounted for separately.
 mapped={t['table'] for t in tables if t['case']==ci};caseout['non_chain_tables']=[]
 for ti,tt in enumerate(case['tables']):
  if ti in mapped:continue
  reasons=[];lines+=['','Non-chain measurement table '+str(ti+1)+':','']
  for rr in tt[2:]:
   label=rr.strip('|').split('|')[0].strip();reason='historical timestamp or incomplete-output diagnostic; no exact instrumentation source and valid-output association verified for full-CI remeasurement'
   reasons.append(dict(original_row=rr,not_remeasured=reason));lines.append('- '+label+': not re-measured: '+reason.rstrip('.')+'.')
  caseout['non_chain_tables'].append(dict(table=ti,rows=reasons))
 # Every quoted µs claim is registered with a measured replacement or an explicit restriction.
 lines+=['','Quoted-number audit:','']
 for qi,text in enumerate(case['quoted_numbers']):
  explicit=quote_experiments(ci,qi)
  if explicit:
   for r in explicit:
    if 'median_us' in r:
     lines.append('- Quote '+str(qi+1)+': `'+r['label']+'` '+fmt(r['median_us'])+' µs, paired Δ vs `'+r['comparator']+'` '+fmt(r['paired_delta_vs_previous_us'])+' µs.');noise=max(noise,r['paired_range_us'])
     if r.get('historical_baseline_not_remeasured'):lines.append('  Historical paired delta not re-measured: '+r['historical_baseline_not_remeasured']+'.')
    else:lines.append('- Quote '+str(qi+1)+': `'+r['label']+'`: not re-measured: '+r['not_remeasured']+'.')
   caseout['quoted_claims'].append(dict(original_claim=text,replacements=explicit));continue
  reason=None
  if (ci,qi+1) in {(1,12),(2,29),(2,31),(6,12),(6,15)}:reason='The historical epilogue, data-stream or first/last-MFMA attribution requires timestamp instrumentation without a verified immutable source and full-rotation association.'
  elif (ci,qi+1) in {(2,6),(2,18)}:reason='The historical claim compares shared activations with rotating activations; shared-activation measurements are outside this study.'
  elif (ci,qi+1) in {(5,14),(7,12)}:reason='The historical weight-stream-only diagnostic omits the required activation stream and cannot pass the mandated strict FP32 check.'
  elif (ci,qi+1) in {(6,16),(7,6),(7,13),(7,14)}:reason='The historical split-K cost or projected saving relies on a diagnostic without the required final reduction; it cannot pass the mandated strict FP32 check.'
  elif (ci,qi+1) in {(3,9),(3,10),(3,11),(3,12),(3,13),(6,2),(6,9),(7,3),(2,27)}:reason='Historical FlyDSL ablation changes its kernel configuration; this study requires the plain AITER call with the shipped vLLM configuration only.'
  elif not re.search(r'\d+(?:\.\d+)?(?:\s*(?:to|→|–|−|\-|/|,|\+)[\s+−~-]*\d+(?:\.\d+)?)*\s*µs',text):reason='measurement-method statement; current run counts, order gates and timer windows are documented above, with no historical performance value to replace'
  elif 'bf16 partials' in text.lower():reason='The historical BF16-partial variant failed the mandated strict FP32 check.'
  elif re.search(r'wrong (output|results)|no (weight |activation |split-K |loads)|weights.only|MFMA removed|dropping .*MFMA|empty kernel|no-load|no loads|weights alone|activations alone|without any data movement|without any exchange|no fixup',text,re.I):reason='The historical diagnostic omits required computation, input loads or split-K fixup and cannot pass the mandated strict FP32 check.'
  elif any(x in text.lower() for x in ['shared activation','shared ones','fresh vs shared']):reason='the historical shared-activation comparison is outside the required full-rotation binding; only the full-rotation chain values above are replacements'
  elif any(x in text.lower() for x in ['sweep','other config','fastest config','flydsl\'s own fixture','flydsl best','flydsl tuned','flydsl\'s best','leading config']):reason='the historical alternate FlyDSL configs or fixture are outside the required shipped vLLM comparator; the paired shipped-config values above replace the comparator claims'
  elif any(x in text.lower() for x in ['wave','timestamp','traces','cycles','ns-per','ns of','per weight buffer','clustered in time','slow state','earlier version']):reason='no exact source and instrumentation association for this historical timing attribution was verified in the new environment'
  refs=[]
  if re.search(r'^(?:\*\*(?:Headline|Full rotation)|Final(?: \([^)]*\))? vs|[- ]*Final vs|[- ]*Chain B is|[- ]*The full.rotation continuation)',text):
   chosen={0:{4:0,5:0},1:{2:0,5:0},2:{1:1,2:2,7:1,8:1,15:2},4:{2:0,5:0},5:{3:0,7:0},6:{5:0,7:0},7:{4:0,5:0},8:{2:0}}.get(ci,{}).get(qi+1,len(caseout['tables'])-1)
   t=caseout['tables'][chosen]; rr=next(r for r in chains if r['case']==ci and r['shape']==t['shape']);dd=runs(rr);nn={0:{5:'s5_s5ds'},2:{8:'b512_c12'},4:{5:'m1792_prs'}}.get(ci,{}).get(qi+1,t['final'])
   if 'Headline' in text:
    mm=re.search(r'M=(\d+) N=(\d+) K=(\d+)',text)
    if mm:
     mm_,nn_,kk_=map(int,mm.groups());sr=next(x for x in summary if (x['M'],x['N'],x['K'])==(mm_,nn_,kk_));z=sr['variants'].get('ours')
     if z:refs.append(dict(label='status-final-'+sr['shape'],median_us=z['median_us'],paired_delta_vs_previous_us=z['paired_delta_vs_flydsl_us']))
   elif nn in dd[0]['timing']:refs.append(dict(label=nn,median_us=median(dd,nn),paired_delta_vs_previous_us=paired(dd,nn,'flydsl')))
   if refs:reason=None
  for tab in caseout['tables']:
   for q in tab['rows']:
    opts=re.findall(r'`([^`]+)`',q['original_description'])
    if q.get('median_us') is not None and any(o in text for o in opts):refs.append(dict(label=q['label'],median_us=q['median_us'],paired_delta_vs_previous_us=q['paired_delta_vs_previous_us']))
  if not reason and refs:
   rec=dict(original_claim=text,replacements=refs);shown='; '.join(f"`{q['label']}` {fmt(q['median_us'])} µs"+(f", paired step Δ {fmt(q['paired_delta_vs_previous_us'])} µs" if q['paired_delta_vs_previous_us'] is not None else '') for q in refs)
   lines.append('- Quote '+str(qi+1)+': '+shown+'.')
  else:
   reason=reason or 'no exact source and launch association for the quoted historical experiment was verified; it is not replaced by a nearby cumulative chain row'
   rec=dict(original_claim=text,not_remeasured=reason);lines.append('- Quote '+str(qi+1)+': not re-measured: '+reason.rstrip('.')+'.')
  caseout['quoted_claims'].append(rec)
 caseout['other_quoted_metrics']=read(W/'specs/other-quoted-metrics.json')[ci]['claims']
 if caseout['other_quoted_metrics']:
  lines+=['','Other quoted instrumentation metrics:','']
  for qi,q in enumerate(caseout['other_quoted_metrics']):lines.append('- Metric '+str(qi+1)+': not re-measured: '+q['not_remeasured'])
 lines+=['',f'Run-to-run noise: the largest range of paired Δs for these measured comparisons is {fmt(noise)} µs.'];caseout['noise_largest_paired_delta_range_us']=noise;caseout['measured_shapes']=[measured(r) for r in chains if r['case']==ci];allres.append(caseout)
(W/'results.json').write_text(json.dumps(dict(status_table=summary,case_studies=allres),indent=2)+'\n');(W/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('SUMMARIZED',len(summary),'status shapes',len(allres),'case sections')
