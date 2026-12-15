"""Keep wheel Python metadata; use exclusively the full CI prefix for all native ROCm bytes."""
from pathlib import Path
import sysconfig,shutil,json,hashlib
W=Path('/workspace');site=Path(sysconfig.get_path('purelib'));records=[]
for root in sorted(site.glob('_rocm_sdk*')):
 if not root.is_dir() or '.dist-info' in root.name:continue
 changes=[]
 for child in sorted(root.iterdir()):
  if child.name=='__pycache__' or child.suffix=='.py':continue
  if child.is_symlink():child.unlink()
  elif child.is_dir():shutil.rmtree(child)
  else:child.unlink()
  target=Path('/opt/rocm')/child.name
  if target.exists():child.symlink_to(target,target_is_directory=target.is_dir());changes.append(dict(path=str(child),target=str(target)))
 records.append(dict(package_root=str(root),native_paths=changes))
(W/'results/rocm-python-ci-prefix-adapter.json').write_text(json.dumps(records,indent=2)+'\n');print(records,flush=True)
