from pathlib import Path
import gzip
root=Path(__file__).resolve().parents[1]/'kernels'
for sub in ['hand','diagnostics']:
 for p in (root/sub).glob('*.gz'):p.with_suffix('').write_bytes(gzip.decompress(p.read_bytes()))
