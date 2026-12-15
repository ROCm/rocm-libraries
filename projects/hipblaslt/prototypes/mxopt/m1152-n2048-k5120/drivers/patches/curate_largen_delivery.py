"""Package this study's sources and evidence without raw captures or built ELF files."""
from pathlib import Path
import argparse,shutil,json,hashlib
p=argparse.ArgumentParser();p.add_argument('prefix');p.add_argument('folder');p.add_argument('kernel_dir');p.add_argument('capture_shape');a=p.parse_args();W=Path(__file__).resolve().parents[1];D=W/'deliveries'/a.folder;assert (D/'RESULTS.md').exists()
files=[]
def copy(src,relative):
 dst=D/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);files.append(dict(path=str(relative),bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
for src in (W/'kernels'/a.kernel_dir).rglob('*'):
 if src.is_file() and src.suffix in ['.s','.json']:copy(src,Path('kernels')/src.relative_to(W/'kernels'/a.kernel_dir))
for src in (W/'specs').glob(a.prefix+'*'):
 if src.name.endswith('-plan-draft.json'):
  (D/'specs'/src.name).unlink(missing_ok=True);continue
 if src.is_file() and src.suffix=='.json':copy(src,Path('specs')/src.name)
for base in ['results','results/validation']:
 for src in (W/base).glob(a.prefix+'*'):
  if src.is_file() and src.suffix in ['.json','.jsonl','.log']:copy(src,Path(base)/src.name)
for src in (W/'results/cap'/('hipbmm-'+a.capture_shape)).rglob('*.json'):copy(src,Path('capture')/src.relative_to(W/'results/cap'/('hipbmm-'+a.capture_shape)))
for src in [W/'results/generator-python-install.json',W/'specs/largen-default-solution.json',W/'specs/python-packages.json',W/'specs/source-provenance.json']:
 if src.exists():copy(src,Path('provenance')/src.name)
if (W/'specs/flydsl-rotation-historical-audit.json').exists():copy(W/'specs/flydsl-rotation-historical-audit.json',Path('provenance/flydsl-rotation-historical-audit.json'))
if a.prefix=='largen2':
 (D/'MEASUREMENT-AUDIT.md').write_text('# Measurement exclusions and launch corrections\n\nThe initial `largen2-screen` measurements are excluded from RESULTS.md and SCREENING.md: two slots supplied 399.293 MiB of actual bound FlyDSL operands, below the required 400 MiB. Accepted batches use three slots with 598.939 MiB of distinct bound FlyDSL X/SX/W/SW operands. Timing records include actual pointer cardinalities and byte counts; the harness rejects insufficient rotation before replay. The original files remain diagnostic evidence only.\n\nThe first corrected half-tile launch changed the grid stride while retaining the native capture’s skTiles=3200 and SKItersPerWG=48. That entered an incorrect split-tile workspace path and stalled; the exact owned test process was stopped and its audit retained. Accepted half-tile one-job variants explicitly use physical grid=6400, skGrid=6400, skTiles=0, SKItersPerWG=0 and the captured kernel info1=8196. These launch corrections retain the generated source bytes and pass the same head/tail, negative, strict, determinism and stress checks as the final.\n')
if a.prefix=='largen1':
 for name in ['source-provenance-task-b1-delivered.json','rt-task-b1-final.py']:
  src=W/'specs/harness-history'/name
  if src.exists():copy(src,Path('provenance/harness-history')/name)
 for pattern in ['largen-generator*.log','largen-preparation.log','largen-library-summary.json']:
  for src in (W/'results').glob(pattern):copy(src,Path('results')/src.name)
if (W/'results/largen-gpu-static.json').exists():copy(W/'results/largen-gpu-static.json',Path('provenance/largen-gpu-static.json'))
for src in D.iterdir():
 if src.is_file() and src.name!='artifact-manifest.json':files.append(dict(path=src.name,bytes=src.stat().st_size,sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
(D/'artifact-manifest.json').write_text(json.dumps(files,indent=2)+'\n');print('CURATED',a.folder,len(files),sum(f['bytes'] for f in files),flush=True)
