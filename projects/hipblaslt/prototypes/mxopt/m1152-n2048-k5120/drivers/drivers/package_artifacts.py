"""Package readable chain kernels and the evidence used by the final review."""
from pathlib import Path
import hashlib,json,os,shutil
w=Path(__file__).resolve().parents[1]
case=w/'checkout/projects/hipblaslt/prototypes/mxopt/m1152-n2048-k5120'
tag=os.environ.get('CONV_FINAL_TAG','combined242')
kernel_dir=w/os.environ.get('CONV_KERNELS','combined242-kernels')
if case.exists():shutil.rmtree(case)
case.mkdir(parents=True)
k=case/'kernels';k.mkdir()
rows=json.loads((w/'specs'/f'{tag}-chain.json').read_text())
for row in rows:
 for mode in (0,1):shutil.copy2(kernel_dir/f"{row['label']}-plsin{mode}.s",k)
shutil.copytree(w/'reference-hand',k/'hand')
(k/'default').mkdir()
shutil.copy2(w/'evidence/develop-results/default-develop.disasm',k/'default/2048_5120_1152.disasm')
d=case/'drivers';d.mkdir();(d/'drivers').mkdir();(d/'specs').mkdir();(d/'evidence').mkdir()
# The complete scratch record stays outside Git. Keep only review-referenced
# summaries and complete raw records for the authoritative batches.
keep_tags=[tag,'combined161','handprobe103','handprobe112','handprobe251gpu3','handprobe252gpu3','handprobe253gpu3']
keep_evidence={'diagnostics-summary.json','review3-loop-diff.json','review3-loop-diff-static.json','combined242-cost-attribution.json','sourcev13accum-generation.json','sourcev13accum-native-identity.json','sourcev13accum-accepted-identity.json','sourcev13accum-alloff-generation.json','sourcev13accum-alloff-identity.json','sourcev13accum-prefix-checks.json','sourcev13accum-checks.json','standalone50-identity.json','sourcev13accum-source-identity.json','review3-v13accum-reconstructed-history.json','review3-history-v13accum-ownership.json','hazards-combined242-comparison.json','handprobe212-213-identity.json','map201-workgroups.json','att-rot84-summary.json','artifact-storage.json','standalone50-package-inputs.json','sourcev13accum-source-identity.json','review3-calibrated-regions.json','combined242-manifest-correction.json','hazards-combined242-comparison.json','gencheck-final.log','final-audit.json','packaged-manifest-audit.json','review3-native-registers-summary.json','shutdown-develop.json'}
# Retain compact diagnostic summaries to support the narrative without large
# ATT dumps, compiler outputs, capture tensors, or failed-source copies.
keep_evidence.update(p.name for p in (w/'evidence').glob('*-control-summary.json'))
keep_evidence.update(p.name for p in (w/'evidence').glob('*-source.json') if p.stat().st_size<100000)
keep_evidence.update(p.name for p in (w/'evidence').glob('*-inverse*.json') if p.stat().st_size<300000)
keep_evidence.update(p.name for p in (w/'evidence').glob('*-attribution.json'))
for t in keep_tags:
 keep_evidence.update({t+'-summary.json',t+'-batch-audit.json',t+'-control-summary.json'})

def copy_record(source,target):
 target.parent.mkdir(parents=True,exist_ok=True)
 if source.suffix=='.json':
  target.write_text(json.dumps(json.loads(source.read_text()),separators=(',',':'))+'\n')
 else:shutil.copy2(source,target)
for name in sorted(keep_evidence):
 p=w/'evidence'/name
 if p.exists():copy_record(p,d/'evidence'/name)
for dirname in ('hazards-combined242','develop-results'):
 for p in (w/'evidence'/dirname).glob('*'):
  if p.is_file() and p.suffix in ('.json','.log') and p.stat().st_size<2000000:copy_record(p,d/'evidence'/dirname/p.name)
native_by_hash={hashlib.sha256(p.read_bytes()).hexdigest():p.name for p in k.glob('*.s')}
manifest_paths=[]
for t in keep_tags:
 p=w/'specs'/(t+'.json')
 if p.exists():
  copy_record(p,d/'original-specs'/p.name)
  manifest=json.loads(p.read_text())
  for variant in manifest[0]['variants']:
   old=variant['spec']; source=old.split('=',1)[1].split(':')[1]
   if source.startswith('/workspace/reference-hand/'):
    new='/review/kernels/hand/'+Path(source).name
   elif source.startswith(('/workspace/combined242-kernels/','/workspace/combined154-kernels/','/workspace/develop-kernels/')):
    name=native_by_hash.get(variant.get('sha256'))
    assert name,(t,variant['label'],source)
    new='/review/kernels/'+name
   else:continue
   variant['spec']=old.replace(source,new)
   manifest_paths.append(dict(tag=t,label=variant['label'],original=source,packaged=new,sha256=variant['sha256']))
  (d/'specs'/p.name).write_text(json.dumps(manifest,separators=(',',':'))+'\n')
 for p in (w/'evidence/remote-results').glob(t+'*'):
  if p.is_file() and p.suffix in ('.json','.jsonl','.log') and p.stat().st_size<3000000:copy_record(p,d/'evidence/remote-results'/p.name)
 for p in (w/'evidence/remote-results/validation').glob(t+'*'):
  if p.suffix in ('.json','.log'):copy_record(p,d/'evidence/remote-results/validation'/p.name)
(d/'evidence/packaged-manifest-paths.json').write_text(json.dumps(manifest_paths,indent=2)+'\n')
for name in ('graph-counts-'+tag+'.json','acceptedv13accum.log','prefixv13accum.log','checkv13accum.log'):
 p=w/'evidence/remote-results'/name
 if p.exists():copy_record(p,d/'evidence/remote-results'/name)
for name in ('chain.json','config.json','hand-chain.json',tag+'-chain.json','review3-v11-prefixes.json'):
 if name in ('chain.json','config.json'):shutil.copy2(w/'specs'/name,d/'specs'/name)
 else:copy_record(w/'specs'/name,d/'specs'/name)
# Copy the actual diagnostic kernels required by the retained manifests;
# chain kernels and frozen hand references have one readable owner above.
seen=set()
for tag_name in keep_tags:
 spec=w/'specs'/(tag_name+'.json')
 if not spec.exists():continue
 for variant in json.loads(spec.read_text())[0]['variants']:
  source=variant['spec'].split('=',1)[1].split(':')[1]
  if not source.startswith('/workspace/'):continue
  rel=Path(source.removeprefix('/workspace/'))
  if rel.parts[0] in ('reference-hand','develop-kernels','combined242-kernels','combined154-kernels'):continue
  p=w/rel
  if p.is_file() and rel not in seen:
   seen.add(rel);copy_record(p,d/rel)
# Earlier diagnostic sources remain in scratch; the selected calibrated probes are self-contained.

copy_record(w/'specs/review3develop.json',d/'review3develop.json')
# Reproduction and review drivers only; implementation experiments stay in
# scratch. These files must not mutate the generator or accepted kernels.
names=['generate.py','review3_loop_diff.py','verify_batch.py','summarize.py','summarize_controls.py','final_audit.py','build_results.py','verify_accepted_develop.py','verify_prefixes_develop.py','scan_hazards.py','hazscan.py','batch_develop.py','batch_develop_gpu3.py','count_develop.py','create_develop_cpu.py','create_develop_gpu4.py','create_develop_gpu3.py','install_environment.py','handprobe105.py','handprobe110.py','package_artifacts.py','attribute_regions.py','shutdown_develop.py']
for name in names:shutil.copy2(w/'drivers'/name,d/'drivers'/name)
for name in ('conv2048-hand251.py',):
 shutil.copy2(w/'drivers'/name,d/'drivers'/name)
p=d/'drivers/generate.py';t=p.read_text();t=t.replace("W/'checkout'", "next((p for p in W.parents if (p/'projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py').is_file()), W/'checkout')");p.write_text(t)
for dirname in ('patches',):
 shutil.copytree(w/'runtime'/dirname,d/dirname,ignore=shutil.ignore_patterns('__pycache__'))
for dirname in ('scripts','shim'):
 shutil.copytree(w/'runtime/asmlab'/dirname,d/'asmlab'/dirname,ignore=shutil.ignore_patterns('__pycache__','*.so'))
for name in ('results.json','RESULTS.md','DIAGNOSTICS.md','REVIEW3-RESPONSE.md','REVIEW3-LOOP-DIFF.md','COMBINED242-CHECKPOINT.md'):
 if (w/name).exists():shutil.copy2(w/name,case/name)
(d/'README.md').write_text('''# Native descriptor 1152×2048×5120 reproduction

The generator uses hipBLASLt descriptor M=1152, N=2048, K=5120. PyTorch X=[2048,5120], W=[1152,5120], Y=[2048,1152]. The readable 50 kernels and 24 frozen hand references are under ../kernels. RESULTS.md and results.json record paired timing, the final verdict and measured limitations.

Use the complete pinned DEVELOP environment recorded in evidence/develop-results, with shared/develop-rocm mounted read-only at /opt/rocm. From this directory run `CONV_OUTPUT=regenerated CONV_RECORD=standalone-generation.json /dev/shm/rkayaith-devbase-20261214/shared/generator-venv-develop/bin/python drivers/generate.py`. It finds the containing repository, emits native instruction objects and assembles each kernel. Compare the 50 hashes with evidence/sourcev13accum-generation.json. No assembly patch is involved in chain generation.

GPU replay requires an isolated private container and a separately authorized device/time window. create_develop_cpu.py, create_develop_gpu4.py and create_develop_gpu3.py record the exact mounts/image; adapt the task namespace. The GPU-free environment installation is install_environment.py, followed by asmlab/shim/build.sh and the torch/AITER smoke checks. Mount the complete case directory read-only at /review and its drivers directory as /workspace; packaged manifests resolve readable native/hand sources under /review/kernels. original-specs preserves the measured paths and evidence/packaged-manifest-paths.json records the byte-preserving path translation. Run batch_develop.py with specs/combined242.json to repeat full/head/tail/negative validation and three sustained rotated orders; count_develop.py counts the graph launches. Update the grant-end file before replay. Input preparation, quantization and library selection remain outside timed invocations.

The frozen legacy ABI capture, DEVELOP default capture, full ATT dumps and failed experimental sources remain in the task scratch directory and remote task workspace recorded in artifact-storage.json, with SHA256 manifests. These large binary captures are omitted from this review artifact. Replay of the legacy hand kernels requires restoring those captures to /workspace/legacy-cap; the DEVELOP default goes to /workspace/results/cap/hipbmm-2048_5120_1152. Generator reproduction and identity checks need no captures.

Hand probes are diagnostic assembly replacements only. Their retained scripts, manifests and complete validating/timing records identify real instruction replacements and instrumentation overhead. They do not modify production generator output. Measurements from independent sets are never added to estimate a gap.
''')
files=[p for p in case.rglob('*') if p.is_file()];total=sum(p.stat().st_size for p in files)
assert all(p.stat().st_size<=10*2**20 for p in files)
assert total<100*2**20,total
print('PACKAGED',len(files),round(total/2**20,3),case)
